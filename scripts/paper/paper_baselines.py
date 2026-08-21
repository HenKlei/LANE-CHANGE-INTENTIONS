"""Our two filter methods vs. all external baselines that do NOT use the filter.

On the same compact-16 observation, balanced K=L=R eval, and shared split, we compare
our methods -- filter-GMM and filter-GBM (recursive Bayes filter, GMM resp. GBM
emission) -- against three baselines:

  (a) lateral-velocity threshold -- predict a change if |v_y| exceeds a trained
      threshold, side from the empirical sign of v_y*v_x; ego kinematics only, so it
      is unaffected by neighbour dropout (a flat floor).
  (b) per-frame GBM -- the same GBM emission taken as a stand-alone classifier
      (per-frame argmax, NO filter); isolates the value the recursive filter adds.
  (c) window-stacked GBM -- concatenate the last STACK_W frames into one flat vector
      and predict with a GBM: a LEARNED temporal integrator WITHOUT the Bayes filter.
      STACK_W is swept (short/long) to check whether long, high-dim windows hurt.

Reports balanced accuracy vs. horizon (clean) and, at REF_H, vs. neighbour-dropout
rate. Under dropout the GBM baselines are LOCF-imputed (the strongest imputation),
filter-GMM uses analytic marginalisation, and the lateral-velocity floor is flat.
(TN2 is metric-incompatible with this balanced-accuracy figure -- it is compared
under its matched plain-accuracy protocol in Table 1 instead.)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import (FPS, GBM_PARAMS, load_context, calib_eval_split,
                            occlusion_setup, stack_windows, transition_matrix, train_gbm)
from src.intention_filter import (scope_features, fit_classifier, predict_proba_3class,
                                  scaled_likelihood)
from src.intention_eval import (label_band, sample_instants, sample_balanced_instants,
                                beliefs_at)
from src.occlusion import column_drop, locf_impute, slot_dropout
from src.feature_reduction import GenerativeGMM

# ============================== CONFIG (adjustable) ==============================
HORIZONS = [1, 2, 3, 4, 5, 6]
REF_H = 4
STACK_W_S = [0.4, 1.6]                       # stack-window lengths (short, long)
W_S = 0.4                                    # recursive-filter window (filter-GMM/GBM)
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
DROPOUT_RATES = [0.0, 0.2, 0.4, 0.6, 0.8]
DROPOUT_TYPES = ["iid", "bursty"]
BURST_LEN_S = 1.0
N_SEEDS = 3
DROPOUT_STACK_W_S = 0.4                       # stack window used in the dropout sweep
CALIB_EVAL_SEED = 7
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
# ================================================================================

burst_len = BURST_LEN_S * FPS
w = int(round(W_S * FPS))

print("building context ...")
ctx = load_context(fps=FPS)
feats = scope_features("compact"); D = len(feats)
VX, VY = feats.index("vx"), feats.index("vy")
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
n = len(ctx.df)
X_full = ctx.df[feats].values                             # (n, D) clean per-frame features

_, eval_keys = calib_eval_split(ctx, CALIB_EVAL_SEED)
occ = occlusion_setup(ctx, feats, eval_keys)
col_slots, droppable, slot_pos = occ.col_slots, occ.droppable, occ.slot_pos
eval_idx, feat_mean, eval_tid = occ.idx, occ.feat_mean, occ.tid

# previous observed frame per row -- LOCF fill for dropout-augmented GBM training
_prev_g = np.full(n, -1)
for _k in ctx.keys:
    _g = ctx.g_idx[_k]
    _prev_g[_g[1:]] = _g[:-1]


def _xprev(rows):
    """LOCF fill (previous observed frame) for training instants; track-start -> mean."""
    tp = _prev_g[rows]
    xp = X_full[np.where(tp >= 0, tp, 0)].copy(); xp[tp < 0] = feat_mean
    return xp


def stack(rows, Xsrc, sw):
    return stack_windows(ctx, rows, Xsrc, sw)


# ---------------- (1) rule-based lateral-kinematics classifier ----------------
def fit_rule(y):
    r, l = sample_balanced_instants(ctx, train_subset, y, 0)
    vy = X_full[r, VY]; vx = X_full[r, VX]
    left_sign = np.sign(np.mean((vy * vx)[l == 1])) or 1.0     # empirical L direction
    best_t, best_acc = 0.0, -1
    for t in np.quantile(np.abs(vy), np.linspace(0.1, 0.95, 20)):
        pred = rule_predict(vy, vx, t, left_sign)
        a = balanced_accuracy_score(l, pred)
        if a > best_acc:
            best_acc, best_t = a, t
    return best_t, left_sign


def rule_predict(vy, vx, t, left_sign):
    pred = np.zeros(len(vy), int)                             # K
    change = np.abs(vy) >= t
    side_left = np.sign(vy * vx) == left_sign
    pred[change & side_left] = 1
    pred[change & ~side_left] = 2
    return pred


# ---------------- (2) window-stacked GBM ----------------
def eval_clean(H):
    y = label_band(ctx, 0.0, H)
    tr, tl = sample_instants(ctx, train_subset, y, 0)
    row = {"H": H}
    # rule-based (flat vs dropout; uses kinematics only)
    t, ls = fit_rule(y)
    ra = []
    for sd in range(N_SEEDS):
        er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + sd)
        ra.append(balanced_accuracy_score(el, rule_predict(X_full[er, VY], X_full[er, VX], t, ls)))
    row["rule"] = 100 * np.mean(ra)
    # stacked GBM at each stack window
    for sw_s in STACK_W_S:
        sw = int(round(sw_s * FPS))
        gbm = fit_classifier(stack(tr, X_full, sw), tl, "gbm", GBM_PARAMS)
        acc = []
        for sd in range(N_SEEDS):
            er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + sd)
            acc.append(balanced_accuracy_score(el, predict_proba_3class(gbm, stack(er, X_full, sw)).argmax(1)))
        row[f"stackGBM_{sw_s}s"] = 100 * np.mean(acc)
    # our methods: per-frame GBM (no filter), filter-GBM, filter-GMM (all compact-16)
    prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
    gbm_pf = train_gbm(ctx, feats, tr, tl, augment=True, fill=_xprev(tr), occ=occ)  # LOCF-augmented
    gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(X_full[tr], tl)
    A = transition_matrix(ctx, y)
    llb = np.zeros((n, 3)); llb[eval_idx] = scaled_likelihood(predict_proba_3class(gbm_pf, X_full[eval_idx]), prior)
    llg = np.zeros((n, 3)); llg[eval_idx] = gmm.likelihood(X_full[eval_idx])
    dummy = np.zeros((n, 3)); pf, fb, fg = [], [], []
    for sd in range(N_SEEDS):
        er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + sd)
        pf.append(balanced_accuracy_score(el, predict_proba_3class(gbm_pf, X_full[er]).argmax(1)))
        fb.append(balanced_accuracy_score(el, beliefs_at(ctx, er, w, dummy, llb, A, None).argmax(1)))
        fg.append(balanced_accuracy_score(el, beliefs_at(ctx, er, w, dummy, llg, A, None).argmax(1)))
    row["per-frame GBM"] = 100 * np.mean(pf)
    row["filter-GBM"] = 100 * np.mean(fb)
    row["filter-GMM"] = 100 * np.mean(fg)
    return row


print("\n===== external baselines: balanced accuracy vs horizon (clean) =====")
clean_rows = [eval_clean(H) for H in HORIZONS]
res = pd.DataFrame(clean_rows)
cols = ["filter-GMM", "filter-GBM", "per-frame GBM", "rule"] + [f"stackGBM_{s}s" for s in STACK_W_S]
print("  H | " + " ".join(f"{c:>14}" for c in cols))
for _, r in res.iterrows():
    print(f"  {int(r.H)} | " + " ".join(f"{r[c]:>14.1f}" for c in cols))
res.to_csv(FIG / "paper_baselines_clean.csv", index=False)

# ---------------- dropout robustness of the stacked GBM (REF_H) ----------------
print(f"\n===== stacked-GBM (STACK_W={DROPOUT_STACK_W_S}s) robustness at h={REF_H}s (LOCF imputed) =====")
y = label_band(ctx, 0.0, REF_H)
tr, tl = sample_instants(ctx, train_subset, y, 0)
sw = int(round(DROPOUT_STACK_W_S * FPS))
gbm = fit_classifier(stack(tr, X_full, sw), tl, "gbm", GBM_PARAMS)
gbm_pf = train_gbm(ctx, feats, tr, tl, augment=True, fill=_xprev(tr), occ=occ)  # LOCF-augmented per-frame / filter-GBM
gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(X_full[tr], tl)  # filter-GMM emission
prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
A = transition_matrix(ctx, y); dummy = np.zeros((n, 3))
# flat rule-based reference at REF_H (kinematics only -> unaffected by dropout)
t, ls = fit_rule(y)
_rr = []
for sd in range(N_SEEDS):
    er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + sd)
    _rr.append(balanced_accuracy_score(el, rule_predict(X_full[er, VY], X_full[er, VX], t, ls)))
rule_ref = np.mean(_rr)
drop = {dt: [] for dt in DROPOUT_TYPES}          # stacked-GBM (LOCF)
filt = {dt: [] for dt in DROPOUT_TYPES}          # filter-GBM (LOCF emission)
pfd = {dt: [] for dt in DROPOUT_TYPES}           # per-frame GBM (LOCF, no filter)
gmf = {dt: [] for dt in DROPOUT_TYPES}           # filter-GMM (analytic marginalisation)
for dt in DROPOUT_TYPES:
    for rho in DROPOUT_RATES:
        acc = []; facc = []; pfacc = []; gacc = []
        for sd in range(N_SEEDS):
            dcol = column_drop(slot_dropout(ctx.g_idx, eval_keys, len(droppable), rho, dt,
                                            700 + sd, burst_len), col_slots, slot_pos)
            X_imp = X_full.copy()
            X_imp[eval_idx] = locf_impute(X_full[eval_idx], dcol, eval_tid, feat_mean)
            er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + sd)
            # GBM baselines see LOCF-imputed inputs; filter-GMM marginalises the dropped columns
            acc.append(balanced_accuracy_score(el, predict_proba_3class(gbm, stack(er, X_imp, sw)).argmax(1)))
            pfacc.append(balanced_accuracy_score(el, predict_proba_3class(gbm_pf, X_imp[er]).argmax(1)))
            llb_full = np.zeros((n, 3))
            llb_full[eval_idx] = scaled_likelihood(predict_proba_3class(gbm_pf, X_imp[eval_idx]), prior)
            facc.append(balanced_accuracy_score(el, beliefs_at(ctx, er, w, dummy, llb_full, A, None).argmax(1)))
            llg_full = np.zeros((n, 3))
            llg_full[eval_idx] = gmm.likelihood_marginal(X_full[eval_idx], ~dcol)
            gacc.append(balanced_accuracy_score(el, beliefs_at(ctx, er, w, dummy, llg_full, A, None).argmax(1)))
        drop[dt].append(100 * np.mean(acc)); filt[dt].append(100 * np.mean(facc))
        pfd[dt].append(100 * np.mean(pfacc)); gmf[dt].append(100 * np.mean(gacc))
    print(f"  {dt}: filter-GMM " + " ".join(f"{a:.1f}" for a in gmf[dt])
          + " | filter-GBM " + " ".join(f"{a:.1f}" for a in filt[dt])
          + " | per-frame " + " ".join(f"{a:.1f}" for a in pfd[dt])
          + " | stack " + " ".join(f"{a:.1f}" for a in drop[dt]))
print(f"  lateral-velocity threshold (flat): {100*rule_ref:.1f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
res.plot(x="H", y=cols, marker="o", ax=ax[0]); ax[0].set_xlabel("horizon h (s)")
ax[0].set_ylabel("balanced accuracy %"); ax[0].set_title("methods vs baselines: horizon (clean)")
for dt in DROPOUT_TYPES:
    ax[1].plot(DROPOUT_RATES, gmf[dt], "*-", label=f"filter-GMM {dt}")
    ax[1].plot(DROPOUT_RATES, filt[dt], "o--", label=f"filter-GBM {dt}")
    ax[1].plot(DROPOUT_RATES, pfd[dt], "d:", label=f"per-frame GBM {dt}")
    ax[1].plot(DROPOUT_RATES, drop[dt], "s-", label=f"stacked-GBM {dt}")
ax[1].axhline(100 * rule_ref, color="gray", ls=":", label="lateral-velocity (flat)")
ax[1].set_xlabel("neighbour dropout rate"); ax[1].set_ylabel("balanced accuracy %")
ax[1].set_title(f"methods vs baselines under dropout (h={REF_H}s)"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "paper_baselines.png", dpi=130); plt.close()
pd.DataFrame({"rho": DROPOUT_RATES, "rule": [100 * rule_ref] * len(DROPOUT_RATES),
              **{f"filterGMM_{dt}": gmf[dt] for dt in DROPOUT_TYPES},
              **{f"filterGBM_{dt}": filt[dt] for dt in DROPOUT_TYPES},
              **{f"perFrameGBM_{dt}": pfd[dt] for dt in DROPOUT_TYPES},
              **{f"stackGBM_{dt}": drop[dt] for dt in DROPOUT_TYPES}}).to_csv(
    FIG / "paper_baselines_dropout.csv", index=False)  # lateral-velocity floor is flat
print("\nsaved figures/paper_baselines.png, paper_baselines_clean.csv, paper_baselines_dropout.csv")
