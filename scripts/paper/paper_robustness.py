"""Paper section 4.2 -- missing-data robustness under realistic partial occlusion.

Both emissions live on the SAME hand-crafted 16-feature `compact` observation, so
this is an apples-to-apples comparison of how each handles missing surrounding-
vehicle features inside the recursive filter:

  * GMM-marg   : generative GMM, absent neighbour dims MARGINALISED out analytically
  * GMM-impute : same GMM, absent dims filled with the sentinel (open-road) value
  * GBM-impute : discriminative GBM + scaled-likelihood, absent dims imputed (the B path)

Dropout is realistic PARTIAL occlusion: each neighbour SLOT is dropped per-frame
(iid) or in correlated bursts (per-slot 2-state Markov chain, mean BURST_LEN_S);
ego kinematics are always retained. Complete-blackout dropout is deliberately NOT
modelled (unrealistic; every method just decays to the prior).

Reported on a BALANCED test set (exactly K=L=R). Factorised sweeps:
  R1  balanced accuracy vs dropout probability (incl. 0), h=REF_H, iid & bursty
  R2  balanced accuracy vs prediction horizon at a fixed dropout, iid & bursty
  T2  per-class accuracy / F1 / ECE + confusion matrices at a few dropout rates
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import (FPS, load_context, calib_eval_split, transition_matrix,
                            scatter as _scatter, occlusion_setup, train_gbm)
from src.intention_filter import scope_features, predict_proba_3class, scaled_likelihood
from src.intention_eval import (label_band, sample_instants, sample_balanced_instants,
                                 ece_pchange, classwise_ece, per_class_report, beliefs_at)
from src.feature_reduction import GenerativeGMM
from src.occlusion import column_drop, locf_impute, slot_dropout as _slot_dropout

# ============================== CONFIG (adjustable) ==============================
REF_H = 4                                  # horizon for R1 and T2
HORIZONS = [1, 2, 3, 4, 5, 6]               # for R2
DROPOUT_RATES = [0.0, 0.2, 0.4, 0.6, 0.8]   # R1 sweep (incl. no dropout)
R2_RHO = 0.6                               # fixed dropout for the horizon sweep
TABLE_RATES = [0.0, 0.4, 0.8]              # T2 tables
DROPOUT_TYPES = ["iid", "bursty"]          # per-slot occlusion
BURST_LEN_S = 1.0
W_S = 0.4                                  # filter window (fixed; blackout regime removed)
N_SEEDS = 3
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
N_AUG = 3                                  # dropout-augmented training copies (discriminative)
AUG_MAX_RATE = 0.8                         # training dropout rate ~ U[0, AUG_MAX_RATE]
TRANSITION_ALPHA = 1.0
CALIB_EVAL_SEED = 7                        # matches paper_calibration.py split
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
# marginalisation (ours) vs imputation variants on the GMM, GBM(sentinel) discriminative
# reference, and a predict-only floor (uniform emission -> dynamics only)
METHODS = ["GMM-marg", "GMM-kin", "GMM-sentinel", "GMM-mean", "GMM-LOCF",
           "GBM-sentinel", "GBM-mean", "GBM-LOCF", "floor"]
CONFUSION_METHODS = ["GMM-marg", "GBM-sentinel", "GBM-mean"]   # get confusion matrices in T2
PLOT_METHODS = ["GMM-marg", "GBM-mean", "GMM-sentinel", "GMM-kin", "floor"]  # curated for F3; CSV/Table 2 keep all 9
# ================================================================================

w = int(round(W_S * FPS)); burst_len = BURST_LEN_S * FPS

print("building context ...")
ctx = load_context(fps=FPS)
feats = scope_features("compact")                       # 16 features, both models
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
_, eval_keys = calib_eval_split(ctx, CALIB_EVAL_SEED)   # eval half of the held-out test tracks
n = len(ctx.df)

occ = occlusion_setup(ctx, feats, eval_keys)            # occlusion wiring (shared harness)
col_slots, kin_idx, droppable = occ.col_slots, occ.kin_idx, occ.droppable
slot_pos, absent_vec = occ.slot_pos, occ.absent_vec
eval_idx, X_eval, feat_mean, eval_tid = occ.idx, occ.X, occ.feat_mean, occ.tid


def scatter(ll_eval):
    return _scatter(ll_eval, eval_idx, n)


_AUG = dict(occ=occ, n_aug=N_AUG, max_rate=AUG_MAX_RATE)   # discriminative augmentation kwargs

# previous observed frame per row -- LOCF fill for training-time augmentation
# (single-frame carry-forward analog; track-start instants fall back to the mean)
_prev_g = np.full(n, -1)
for _k in ctx.keys:
    _g = ctx.g_idx[_k]
    _prev_g[_g[1:]] = _g[:-1]
_X_all = ctx.df[feats].values


def build_models(H):
    """Train GMM(compact) + GBM(compact) on horizon-H labels; estimate A."""
    yH = label_band(ctx, 0.0, H)
    tr, tl = sample_instants(ctx, train_subset, yH, 0)
    Xtr = ctx.df.loc[tr, feats].values
    gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(Xtr, tl)
    gmm_kin = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(Xtr[:, kin_idx], tl)
    tr_prev = _prev_g[tr]
    Xprev = _X_all[np.where(tr_prev >= 0, tr_prev, 0)]; Xprev[tr_prev < 0] = feat_mean
    gbm_locf = train_gbm(ctx, feats, tr, tl, augment=True, fill=Xprev, **_AUG)    # LOCF: prev-frame fill
    gbm_sent = train_gbm(ctx, feats, tr, tl, augment=True, fill=absent_vec, **_AUG)
    gbm_mean = train_gbm(ctx, feats, tr, tl, augment=True, fill=feat_mean, **_AUG)
    prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
    A = transition_matrix(ctx, yH, TRANSITION_ALPHA)
    return yH, gmm, gmm_kin, gbm_locf, gbm_sent, gbm_mean, prior, A


_DROP_CACHE = {}


def slot_dropout(rho, dtype, seed):
    """Cached per-slot drop mask over the eval frames (burst_len fixed in this script)."""
    key = (rho, dtype, seed)
    if key not in _DROP_CACHE:                       # mask seed 700+seed matches the other scripts
        _DROP_CACHE[key] = _slot_dropout(ctx.g_idx, eval_keys, len(droppable),
                                         rho, dtype, 700 + seed, burst_len)
    return _DROP_CACHE[key]


def emissions(M, rho, dtype, seed):
    """Full (n,3) filter emissions per method under dropout. GMM (clean-trained):
    marginalisation vs sentinel/mean/LOCF imputation. GBM: each at its best (mixture-
    AUGMENTED) training -- sentinel/mean with a constant fill, LOCF with the previous-
    frame fill. Plus kinematics-only and a predict-only floor."""
    _, gmm, gmm_kin, gbm_locf, gbm_sent, gbm_mean, prior, _ = M
    dcol = column_drop(slot_dropout(rho, dtype, seed), col_slots, slot_pos)
    X_sent = np.where(dcol, absent_vec, X_eval)
    X_mean = np.where(dcol, feat_mean, X_eval)
    X_locf = locf_impute(X_eval, dcol, eval_tid, feat_mean)
    return {
        "GMM-marg":     scatter(gmm.likelihood_marginal(X_eval, ~dcol)),
        "GMM-kin":      scatter(gmm_kin.likelihood(X_eval[:, kin_idx])),  # ignores neighbours -> flat
        "GMM-sentinel": scatter(gmm.likelihood(X_sent)),
        "GMM-mean":     scatter(gmm.likelihood(X_mean)),
        "GMM-LOCF":     scatter(gmm.likelihood(X_locf)),
        "GBM-sentinel": scatter(scaled_likelihood(predict_proba_3class(gbm_sent, X_sent), prior)),
        "GBM-mean":     scatter(scaled_likelihood(predict_proba_3class(gbm_mean, X_mean), prior)),
        "GBM-LOCF":     scatter(scaled_likelihood(predict_proba_3class(gbm_locf, X_locf), prior)),
        "floor":        scatter(np.ones((len(eval_idx), 3))),   # uniform -> dynamics only
    }


def eval_dropout(M, rho, dtype, seed):
    """Balanced-eval predictions + metrics per method at one (rho,dtype,seed)."""
    yH, A = M[0], M[-1]
    ll = emissions(M, rho, dtype, seed)
    er, el = sample_balanced_instants(ctx, eval_keys, yH, 400 + seed)
    dummy = np.zeros((n, 3))                             # unused for w>0
    out = {}
    for m in METHODS:
        b = beliefs_at(ctx, er, w, dummy, ll[m], A, None)
        pred = b.argmax(1)
        out[m] = dict(acc=accuracy_score(el, pred),
                      ece_pc=ece_pchange(1 - b[:, 0], (el != 0).astype(int)),
                      ece_cw=classwise_ece(b, el),
                      el=el, pred=pred)
    return out


# ============================== R1: accuracy vs dropout (REF_H) =================
print(f"\n===== R1: balanced accuracy vs dropout probability (h={REF_H}s, w={W_S}s) =====")
M_ref = build_models(REF_H)
r1 = {dt: {m: [] for m in METHODS} for dt in DROPOUT_TYPES}
t2_pool = {rho: {m: {"el": [], "pred": [], "ece_pc": [], "ece_cw": []} for m in METHODS}
           for rho in TABLE_RATES}
for dt in DROPOUT_TYPES:
    print(f"\n  {dt}:")
    for rho in DROPOUT_RATES:
        acc = {m: [] for m in METHODS}
        for sd in range(N_SEEDS):
            res = eval_dropout(M_ref, rho, dt, sd)
            for m in METHODS:
                acc[m].append(res[m]["acc"])
                if dt == "iid" and rho in TABLE_RATES:      # collect for T2 (iid)
                    t2_pool[rho][m]["el"].append(res[m]["el"])
                    t2_pool[rho][m]["pred"].append(res[m]["pred"])
                    t2_pool[rho][m]["ece_pc"].append(res[m]["ece_pc"])
                    t2_pool[rho][m]["ece_cw"].append(res[m]["ece_cw"])
        for m in METHODS:
            r1[dt][m].append(100 * np.mean(acc[m]))
        print(f"    rho={rho}: " + "  ".join(f"{m}={r1[dt][m][-1]:.1f}" for m in METHODS))

# ============================== R2: accuracy vs horizon (fixed rho) ============
print(f"\n===== R2: balanced accuracy vs horizon (rho={R2_RHO}) =====")
r2 = {dt: {m: [] for m in METHODS} for dt in DROPOUT_TYPES}
for H in HORIZONS:
    M = M_ref if H == REF_H else build_models(H)
    for dt in DROPOUT_TYPES:
        acc = {m: [] for m in METHODS}
        for sd in range(N_SEEDS):
            res = eval_dropout(M, R2_RHO, dt, sd)
            for m in METHODS:
                acc[m].append(res[m]["acc"])
        for m in METHODS:
            r2[dt][m].append(100 * np.mean(acc[m]))
    print(f"  h={H}s: " + "  ".join(
        f"{dt}:{'/'.join(f'{r2[dt][m][-1]:.1f}' for m in METHODS)}" for dt in DROPOUT_TYPES))

# ============================== T2: tables at TABLE_RATES (iid, h=REF_H) =======
print(f"\n===== T2: per-class metrics & confusion (iid, h={REF_H}s) =====")
CLS = ["K", "L", "R"]
t2_rows = []
for rho in TABLE_RATES:
    print(f"\n  --- dropout rho={rho} ---")
    for m in METHODS:
        el = np.concatenate(t2_pool[rho][m]["el"]); pred = np.concatenate(t2_pool[rho][m]["pred"])
        rep = per_class_report(el, pred)
        acc = accuracy_score(el, pred)
        ece_pc = np.mean(t2_pool[rho][m]["ece_pc"]); ece_cw = np.mean(t2_pool[rho][m]["ece_cw"])
        print(f"  {m:<13} acc={100*acc:5.1f}  "
              f"prec(K/L/R)={'/'.join(f'{100*x:.0f}' for x in rep['precision'])}  "
              f"recall(K/L/R)={'/'.join(f'{100*x:.0f}' for x in rep['recall'])}  "
              f"F1(K/L/R)={'/'.join(f'{100*x:.0f}' for x in rep['f1'])}  "
              f"macroF1={100*rep['macro_f1']:.1f}  ECEpc={ece_pc:.3f}  ECEcw={ece_cw:.3f}")
        if m in CONFUSION_METHODS:
            print(f"      confusion [rows=true K/L/R]:\n" +
                  "\n".join("        " + " ".join(f"{v:6d}" for v in row) for row in rep["confusion"]))
        t2_rows.append(dict(rho=rho, method=m, acc=100 * acc,
                            **{f"precision_{c}": 100 * rep["precision"][i] for i, c in enumerate(CLS)},
                            **{f"recall_{c}": 100 * rep["recall"][i] for i, c in enumerate(CLS)},
                            **{f"f1_{c}": 100 * rep["f1"][i] for i, c in enumerate(CLS)},
                            macro_f1=100 * rep["macro_f1"], ece_pc=ece_pc, ece_cw=ece_cw))

# ============================== figures + CSVs =================================
styles = {"GMM-marg": "D-", "GMM-kin": "P-.", "GMM-sentinel": "s--", "GMM-mean": "v--",
          "GMM-LOCF": "^--", "GBM-sentinel": "o:", "GBM-mean": "<:", "GBM-LOCF": ">:",
          "floor": "x-"}
fig, ax = plt.subplots(1, len(DROPOUT_TYPES), figsize=(5.5 * len(DROPOUT_TYPES), 4.6), squeeze=False)
for ci, dt in enumerate(DROPOUT_TYPES):
    for m in PLOT_METHODS:
        ax[0, ci].plot(DROPOUT_RATES, r1[dt][m], styles[m], label=m)
    ax[0, ci].set_xlabel("neighbour dropout probability"); ax[0, ci].set_ylabel("balanced accuracy %")
    ax[0, ci].set_title(f"{dt} occlusion (h={REF_H}s)"); ax[0, ci].legend(fontsize=8)
fig.suptitle("R1 — missing-data robustness on compact (16): marginalise vs impute")
plt.tight_layout(); plt.savefig(FIG / "paper_robustness_dropout.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, len(DROPOUT_TYPES), figsize=(5.5 * len(DROPOUT_TYPES), 4.6), squeeze=False)
for ci, dt in enumerate(DROPOUT_TYPES):
    for m in PLOT_METHODS:
        ax[0, ci].plot(HORIZONS, r2[dt][m], styles[m], label=m)
    ax[0, ci].set_xlabel("prediction horizon h (s)"); ax[0, ci].set_ylabel("balanced accuracy %")
    ax[0, ci].set_title(f"{dt} occlusion (rho={R2_RHO})"); ax[0, ci].legend(fontsize=8)
fig.suptitle("R2 — accuracy vs horizon at fixed dropout (compact 16)")
plt.tight_layout(); plt.savefig(FIG / "paper_robustness_horizon.png", dpi=130); plt.close()

pd.concat([pd.DataFrame({"type": dt, "rho": DROPOUT_RATES, **r1[dt]}) for dt in DROPOUT_TYPES]).to_csv(
    FIG / "paper_robustness_dropout.csv", index=False)
pd.concat([pd.DataFrame({"type": dt, "H": HORIZONS, **r2[dt]}) for dt in DROPOUT_TYPES]).to_csv(
    FIG / "paper_robustness_horizon.csv", index=False)
pd.DataFrame(t2_rows).to_csv(FIG / "paper_robustness_tables.csv", index=False)
print("\nsaved figures/paper_robustness_{dropout,horizon}.png/.csv and paper_robustness_tables.csv")
