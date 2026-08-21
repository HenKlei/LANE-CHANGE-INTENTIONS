"""Training-time dropout — does augmenting the discriminative baselines with
occlusion during training close the gap, and does the generative model need it?

The discriminative GBM is otherwise trained on clean data and tested under dropout
(a train/test mismatch). Here we also train it with dropout AUGMENTATION: each
training instant gets extra copies with per-instant slot dropout at a random rate
~U[0, AUG_MAX_RATE] (a mixture of severities -- we do not assume the test rate),
imputed with the method's OWN rule: the absent-sentinel (sentinel), the feature
mean (mean), or the previous observed frame's value (LOCF -- the per-instant
carry-forward analog). The three share the same dropout masks; only the fill
differs. iid/bursty is a test-time distinction only.

The generative GMM stays CLEAN-trained: marginalisation handles missingness at
inference, so it needs no dropout-aware training (occlusion-agnostic).

Reports balanced accuracy vs test dropout rate (iid + bursty) for:
  GMM-marg (clean)  |  GBM-sentinel {clean, aug}  |  GBM-mean {clean, aug}  |  GBM-LOCF {clean, aug}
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
from src.intention_eval import label_band, sample_instants, sample_balanced_instants, beliefs_at
from src.feature_reduction import GenerativeGMM
from src.occlusion import column_drop, locf_impute, slot_dropout

# ============================== CONFIG (adjustable) ==============================
REF_H = 4
W_S = 0.4
DROPOUT_RATES = [0.0, 0.2, 0.4, 0.6, 0.8]
DROPOUT_TYPES = ["iid", "bursty"]
BURST_LEN_S = 1.0
N_AUG = 3                                   # augmented copies per training instant
AUG_MAX_RATE = 0.8                          # training dropout rate ~ U[0, AUG_MAX_RATE]
N_SEEDS = 3
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
TRANSITION_ALPHA = 1.0
CALIB_EVAL_SEED = 7
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
METHODS = ["GMM-marg", "GBM-sent(clean)", "GBM-sent(aug)",
           "GBM-mean(clean)", "GBM-mean(aug)", "GBM-LOCF(clean)", "GBM-LOCF(aug)"]
# ================================================================================

w = int(round(W_S * FPS)); burst_len = BURST_LEN_S * FPS

print("building context ...")
ctx = load_context()
feats = scope_features("compact")
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
_, eval_keys = calib_eval_split(ctx, CALIB_EVAL_SEED)
n = len(ctx.df)
occ = occlusion_setup(ctx, feats, eval_keys)
eval_idx, X_eval = occ.idx, occ.X

y = label_band(ctx, 0.0, REF_H)
tr, tl = sample_instants(ctx, train_subset, y, 0)
Xtr = ctx.df.loc[tr, feats].values
prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
A = transition_matrix(ctx, y, TRANSITION_ALPHA)

# previous observed frame per training instant -- the LOCF fill for augmentation
# (carry-forward analog for a single-frame drop); track-start instants fall back
# to the feature mean. Same masks as sentinel/mean; only the fill value differs.
prev_g = np.full(len(ctx.df), -1)
for k in ctx.keys:
    g = ctx.g_idx[k]
    prev_g[g[1:]] = g[:-1]
X_all = ctx.df[feats].values
tr_prev = prev_g[tr]
Xprev = X_all[np.where(tr_prev >= 0, tr_prev, 0)]
Xprev[tr_prev < 0] = occ.feat_mean


def scatter(v):
    return _scatter(v, eval_idx, n)


print("training models (GMM clean; GBM clean + mixture-augmented) ...")
gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(Xtr, tl)
_aug = dict(occ=occ, n_aug=N_AUG, max_rate=AUG_MAX_RATE)
gbm_clean = train_gbm(ctx, feats, tr, tl)
gbm_aug_sent = train_gbm(ctx, feats, tr, tl, augment=True, fill=occ.absent_vec, **_aug)
gbm_aug_mean = train_gbm(ctx, feats, tr, tl, augment=True, fill=occ.feat_mean, **_aug)
gbm_aug_locf = train_gbm(ctx, feats, tr, tl, augment=True, fill=Xprev, **_aug)


def gbm_ll(model, X):
    return scatter(scaled_likelihood(predict_proba_3class(model, X), prior))


def eval_dropout(rho, dtype, seed):
    dcol = column_drop(slot_dropout(ctx.g_idx, eval_keys, len(occ.droppable), rho, dtype,
                                    700 + seed, burst_len), occ.col_slots, occ.slot_pos)
    X_sent = np.where(dcol, occ.absent_vec, X_eval)
    X_mean = np.where(dcol, occ.feat_mean, X_eval)
    X_locf = locf_impute(X_eval, dcol, occ.tid, occ.feat_mean)
    ll = {
        "GMM-marg":        scatter(gmm.likelihood_marginal(X_eval, ~dcol)),
        "GBM-sent(clean)": gbm_ll(gbm_clean, X_sent),
        "GBM-sent(aug)":   gbm_ll(gbm_aug_sent, X_sent),
        "GBM-mean(clean)": gbm_ll(gbm_clean, X_mean),
        "GBM-mean(aug)":   gbm_ll(gbm_aug_mean, X_mean),
        "GBM-LOCF(clean)": gbm_ll(gbm_clean, X_locf),
        "GBM-LOCF(aug)":   gbm_ll(gbm_aug_locf, X_locf),
    }
    er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + seed)
    dummy = np.zeros((n, 3))
    return {m: accuracy_score(el, beliefs_at(ctx, er, w, dummy, ll[m], A, None).argmax(1))
            for m in METHODS}


print(f"\n===== training-time dropout: balanced accuracy vs test dropout (h={REF_H}s) =====")
res = {dt: {m: [] for m in METHODS} for dt in DROPOUT_TYPES}
for dt in DROPOUT_TYPES:
    print(f"\n  {dt}:")
    for rho in DROPOUT_RATES:
        acc = {m: [] for m in METHODS}
        for sd in range(N_SEEDS):
            r = eval_dropout(rho, dt, sd)
            for m in METHODS:
                acc[m].append(r[m])
        for m in METHODS:
            res[dt][m].append(100 * np.mean(acc[m]))
        print(f"    rho={rho}: " + "  ".join(f"{m}={res[dt][m][-1]:.1f}" for m in METHODS))

styles = {"GMM-marg": "D-", "GBM-sent(clean)": "s--", "GBM-sent(aug)": "s-",
          "GBM-mean(clean)": "v--", "GBM-mean(aug)": "v-",
          "GBM-LOCF(clean)": "o:", "GBM-LOCF(aug)": "o-"}
fig, ax = plt.subplots(1, len(DROPOUT_TYPES), figsize=(5.6 * len(DROPOUT_TYPES), 4.6), squeeze=False)
for ci, dt in enumerate(DROPOUT_TYPES):
    for m in METHODS:
        ax[0, ci].plot(DROPOUT_RATES, res[dt][m], styles[m], label=m)
    ax[0, ci].set_xlabel("test neighbour dropout rate"); ax[0, ci].set_ylabel("balanced accuracy %")
    ax[0, ci].set_title(f"{dt} occlusion (h={REF_H}s)"); ax[0, ci].legend(fontsize=7)
fig.suptitle("Training-time dropout: clean vs mixture-augmented (GMM clean-trained)")
plt.tight_layout(); plt.savefig(FIG / "paper_train_dropout.png", dpi=130); plt.close()
pd.concat([pd.DataFrame({"type": dt, "rho": DROPOUT_RATES, **res[dt]}) for dt in DROPOUT_TYPES]).to_csv(
    FIG / "paper_train_dropout.csv", index=False)
print("\nsaved figures/paper_train_dropout.png and paper_train_dropout.csv")
