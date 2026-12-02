"""Revision: contribution of neighbouring-vehicle information vs robustness to its loss.

Reviewer request: evaluate every model consistently under three conditions --
  (i)   NO neighbouring-vehicle information (kinematics-only model),
  (ii)  COMPLETE neighbouring-vehicle information (clean compact-16 observation),
  (iii) PARTIALLY missing neighbouring-vehicle information (slot dropout),
so that stable accuracy under dropout can be told apart from a model that simply
does not rely on the neighbours. Also requested: variability for the clean and the
dropout conditions, and separating "dimensionality reduction helps the GMM" from
"genuine robustness" (GMM-marg improving with the dropout rate).

For the latter we add the limiting case rho = 1 (every neighbour slot dropped): the
marginalised GMM then evaluates the KINEMATIC MARGINAL of the compact-16 mixture,
which differs from the separately trained kinematics-only GMM only through the
mixture fit. If GMM-marg at rho = 1 matches GMM-kin, the rise of GMM-marg with rho is
the GMM converging to its better-conditioned low-dimensional marginal, i.e. an
effect of dimensionality and not of robustness.

Models (filter window W_S, both emissions trained as in paper_robustness.py):
  GMM-kin, GMM-marg (compact, clean-trained, marginalisation),
  GBM-kin (clean), GBM-mean and GBM-LOCF (compact, dropout-augmented).
Variability: mean and std over N_SEEDS (evaluation sampling 400+s, dropout mask 700+s,
identical to paper_robustness.py).

Outputs: figures/paper_neighbour_info.csv (-> tab:neighbour-info via build_latex.py)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import (FPS, GBM_PARAMS, load_context, calib_eval_split, transition_matrix,
                            occlusion_setup, train_gbm)
from src.intention_filter import (scope_features, predict_proba_3class, scaled_likelihood,
                                  fit_classifier, windowed_beliefs)
from src.intention_eval import label_band, sample_instants, sample_balanced_instants
from src.feature_reduction import GenerativeGMM
from src.occlusion import column_drop, locf_impute, slot_dropout

# ============================== CONFIG (adjustable) ==============================
HORIZONS = [2, 4, 6]
CONDITIONS = [("full", "none", 0.0), ("partial", "iid", 0.4), ("partial", "iid", 0.8),
              ("partial", "bursty", 0.4), ("partial", "bursty", 0.8), ("all dropped", "iid", 1.0)]
W_S = 0.4
BURST_LEN_S = 1.0
N_SEEDS = 3
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
N_AUG = 3
AUG_MAX_RATE = 0.8
TRANSITION_ALPHA = 1.0
CALIB_EVAL_SEED = 7
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
NEIGHBOUR_MODELS = ["GMM-marg", "GBM-mean", "GBM-LOCF"]
KIN_MODELS = {"GMM-marg": "GMM-kin", "GBM-mean": "GBM-kin", "GBM-LOCF": "GBM-kin"}
# ================================================================================

w = int(round(W_S * FPS)); burst_len = BURST_LEN_S * FPS
print("building context ...")
ctx = load_context(fps=FPS)
feats = scope_features("compact")
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
_, eval_keys = calib_eval_split(ctx, CALIB_EVAL_SEED)
n = len(ctx.df)
occ = occlusion_setup(ctx, feats, eval_keys)
eval_idx, X_eval, feat_mean, eval_tid = occ.idx, occ.X, occ.feat_mean, occ.tid
kin_idx = occ.kin_idx
_AUG = dict(occ=occ, n_aug=N_AUG, max_rate=AUG_MAX_RATE)
_prev_g = np.full(n, -1)
for _k in ctx.keys:
    _g = ctx.g_idx[_k]; _prev_g[_g[1:]] = _g[:-1]
_X_all = ctx.df[feats].values


def full(ll_eval):
    out = np.zeros((n, 3)); out[eval_idx] = ll_eval
    return out


def build(H):
    y = label_band(ctx, 0.0, H)
    tr, tl = sample_instants(ctx, train_subset, y, 0)
    Xtr = _X_all[tr]
    prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
    tr_prev = _prev_g[tr]
    Xprev = _X_all[np.where(tr_prev >= 0, tr_prev, 0)]; Xprev[tr_prev < 0] = feat_mean
    return dict(
        y=y, prior=prior, A=transition_matrix(ctx, y, TRANSITION_ALPHA),
        gmm=GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(Xtr, tl),
        gmm_kin=GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(Xtr[:, kin_idx], tl),
        gbm_kin=fit_classifier(Xtr[:, kin_idx], tl, "gbm", GBM_PARAMS),
        gbm_mean=train_gbm(ctx, feats, tr, tl, augment=True, fill=feat_mean, **_AUG),
        gbm_locf=train_gbm(ctx, feats, tr, tl, augment=True, fill=Xprev, **_AUG))


_MASKS = {}


def emissions(M, dtype, rho, seed):
    key = (dtype, rho, seed)                   # masks do not depend on the horizon
    if key not in _MASKS:
        _MASKS[key] = (slot_dropout(ctx.g_idx, eval_keys, len(occ.droppable), rho,
                                    dtype, 700 + seed, burst_len) if rho > 0
                       else np.zeros((len(eval_idx), len(occ.droppable)), bool))
    dcol = column_drop(_MASKS[key], occ.col_slots, occ.slot_pos)
    X_mean = np.where(dcol, feat_mean, X_eval)
    X_locf = locf_impute(X_eval, dcol, eval_tid, feat_mean)
    p = M["prior"]
    return {"GMM-marg": full(M["gmm"].likelihood_marginal(X_eval, ~dcol)),
            "GMM-kin": full(M["gmm_kin"].likelihood(X_eval[:, kin_idx])),
            "GBM-kin": full(scaled_likelihood(predict_proba_3class(M["gbm_kin"], X_eval[:, kin_idx]), p)),
            "GBM-mean": full(scaled_likelihood(predict_proba_3class(M["gbm_mean"], X_mean), p)),
            "GBM-LOCF": full(scaled_likelihood(predict_proba_3class(M["gbm_locf"], X_locf), p))}


def summarise(per_seed):
    """per_seed: list of (labels, preds). Balanced accuracy, mean and std over seeds."""
    accs = [100 * balanced_accuracy_score(l, p) for l, p in per_seed]
    return dict(acc=np.mean(accs), acc_std=np.std(accs))


rows = []
for H in HORIZONS:
    print(f"\n===== h={H}s (w={W_S}s) =====")
    M = build(H)
    samples = [sample_balanced_instants(ctx, eval_keys, M["y"], 400 + sd) for sd in range(N_SEEDS)]
    for cond, dt, rho in CONDITIONS:
        per = {m: [] for m in ["GMM-kin", "GBM-kin"] + NEIGHBOUR_MODELS}
        for sd in range(N_SEEDS):
            ll = emissions(M, dt, rho, sd)
            er, el = samples[sd]
            for m in per:
                b = windowed_beliefs(ll[m], er, ctx.pos_in_track[er], w, M["A"])
                per[m].append((el, b.argmax(1)))
        for m, ps in per.items():
            if m in KIN_MODELS.values() and cond != "full":
                continue                       # kinematics-only models ignore dropout
            r = dict(H=H, model=m, condition="none" if m in KIN_MODELS.values() else cond,
                     dropout=dt if m not in KIN_MODELS.values() else "-",
                     rho=rho if m not in KIN_MODELS.values() else np.nan, **summarise(ps))
            rows.append(r)
            print(f"  {m:<9} {r['condition']:<12} {r['dropout']:<6} rho={rho:<4} "
                  f"bAcc={r['acc']:5.1f}±{r['acc_std']:.1f}")

res = pd.DataFrame(rows)
res.to_csv(FIG / "paper_neighbour_info.csv", index=False)

print("\n===== summary: none / full / partial(iid 0.4, 0.8) / all dropped -- balanced accuracy =====")
for H in HORIZONS:
    d = res[res.H == H]
    for m in NEIGHBOUR_MODELS:
        none = d[(d.model == KIN_MODELS[m])].acc.values[0]
        get = lambda c, t, r: d[(d.model == m) & (d.condition == c) & (d.dropout == t) & np.isclose(d.rho, r)].acc.values[0]
        print(f"  h={H} {m:<9} none={none:5.1f}  full={get('full', 'none', 0):5.1f}  "
              f"iid0.4={get('partial', 'iid', .4):5.1f}  iid0.8={get('partial', 'iid', .8):5.1f}  "
              f"all-dropped={get('all dropped', 'iid', 1):5.1f}  (neighbour gain full-none = "
              f"{get('full', 'none', 0) - none:+.1f})")
print("\nsaved figures/paper_neighbour_info.csv")
