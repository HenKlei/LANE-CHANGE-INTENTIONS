"""Revision: JOINT sensitivity of the filter window w and the prediction horizon h.

Reviewer request: w and h were varied one at a time; their interaction (w controls
the evidence integrated by the filter, h defines the future interval and the class
labels) should be shown jointly, e.g. as a heat map, and used to support the default
(w, h) = (0.4 s, 4 s).

For every h in HORIZONS the emissions are re-trained exactly as in paper_window.py
(compact-16, clean; GBM mean-fill dropout-augmented, GMM 3 components) and the filter
window is swept over W_SWEEP_S (0 = per-frame posterior, inf = unbounded filter).
Two grids per emission (filter-GBM, filter-GMM):
  * balanced accuracy (mean over N_SEEDS balanced evaluation samplings),
  * label flip-rate (same track subset as paper_window.py).
The heat maps of the paper (fig:window-horizon) show both relative to w=0 at the same h
and are built by build_latex.py (window_horizon_figure). The h=4 row reproduces the
accuracy and flip-rate of paper_window.py (consistency check printed at the end).

Uses the vectorised windowed filter (src.intention_filter.windowed_beliefs), which is
numerically identical to the per-frame loop of the original scripts.

Outputs: figures/paper_window_horizon.csv and paper_window_horizon.png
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
from src.experiment import (FPS, load_context, calib_eval_split, transition_matrix,
                            occlusion_setup, train_gbm)
from src.intention_filter import (scope_features, predict_proba_3class, scaled_likelihood,
                                  forward_filter, windowed_beliefs)
from src.intention_eval import label_band, sample_instants, sample_balanced_instants
from src.feature_reduction import GenerativeGMM

# ============================== CONFIG (adjustable) ==============================
HORIZONS = [1, 2, 3, 4, 5, 6]
W_SWEEP_S = [0.0, 0.2, 0.4, 0.8, 1.6, 3.2, np.inf]
SCOPE = "compact"
N_FLIP_TRACKS = 400                  # as in paper_window.py
MAX_KL_TRACKS = 1000                 # as in paper_window.py (only to reproduce its track subset)
N_SEEDS = 3
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
CALIB_EVAL_SEED = 7
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
EMISSIONS = ["filter-GMM", "filter-GBM"]
# ================================================================================

print("building context ...")
ctx = load_context(fps=FPS)
feats = scope_features(SCOPE)
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
_, eval_keys = calib_eval_split(ctx, CALIB_EVAL_SEED)
n = len(ctx.df)
X = ctx.df[feats].values
occ = occlusion_setup(ctx, feats, eval_keys)

# flip-rate track subset exactly as in paper_window.py (the keep-lane subsample is drawn
# first from the same random stream, so it is kept to reproduce the identical subset)
lc = [k for k in eval_keys if ctx.key_side[k] != 0]
kl_all = [k for k in eval_keys if ctx.key_side[k] == 0]
rng = np.random.RandomState(0)
kl_fa = ([kl_all[j] for j in rng.choice(len(kl_all), MAX_KL_TRACKS, replace=False)]
         if len(kl_all) > MAX_KL_TRACKS else kl_all)
need = list(dict.fromkeys(lc + kl_fa))
flip_tracks = [need[j] for j in rng.choice(len(need), min(N_FLIP_TRACKS, len(need)), replace=False)]
eval_idx = np.concatenate([ctx.g_idx[k] for k in eval_keys])
eval_pos = ctx.pos_in_track[eval_idx]


def beliefs_all(raw, ll, A, w_s):
    """Belief (n,3) on every eval frame for window w_s (0 = raw posterior)."""
    B = np.zeros((n, 3))
    if w_s == 0:
        B[eval_idx] = raw[eval_idx]
    elif not np.isfinite(w_s):
        for k in eval_keys:
            B[ctx.g_idx[k]] = forward_filter(ll[ctx.g_idx[k]], A)
    else:
        B[eval_idx] = windowed_beliefs(ll, eval_idx, eval_pos, int(round(w_s * FPS)), A)
    return B


def flip_rate(B):
    fr = []
    for k in flip_tracks:
        p = B[ctx.g_idx[k]].argmax(1)
        if len(p) > 1:
            fr.append(np.mean(p[1:] != p[:-1]))
    return 100 * float(np.mean(fr))


rows = []
for H in HORIZONS:
    print(f"\n===== h={H}s =====")
    y = label_band(ctx, 0.0, H)
    tr, tl = sample_instants(ctx, train_subset, y, 0)
    gbm = train_gbm(ctx, feats, tr, tl, augment=True, fill=occ.feat_mean, occ=occ)
    gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(X[tr], tl)
    prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
    A = transition_matrix(ctx, y)
    RAW = {e: np.zeros((n, 3)) for e in EMISSIONS}; LL = {e: np.zeros((n, 3)) for e in EMISSIONS}
    RAW["filter-GBM"][eval_idx] = predict_proba_3class(gbm, X[eval_idx])
    LL["filter-GBM"][eval_idx] = scaled_likelihood(RAW["filter-GBM"][eval_idx], prior)
    RAW["filter-GMM"][eval_idx] = gmm.posterior(X[eval_idx])
    LL["filter-GMM"][eval_idx] = gmm.likelihood(X[eval_idx])
    samples = [sample_balanced_instants(ctx, eval_keys, y, 400 + sd) for sd in range(N_SEEDS)]
    for emis in EMISSIONS:
        for w_s in W_SWEEP_S:
            B = beliefs_all(RAW[emis], LL[emis], A, w_s)
            accs = [100 * balanced_accuracy_score(el, B[er].argmax(1)) for er, el in samples]
            r = dict(emission=emis, H=H, w=w_s, acc=np.mean(accs), flip=flip_rate(B))
            rows.append(r)
            print(f"  {emis:<11} w={w_s:<4} acc={r['acc']:5.1f}  flip={r['flip']:5.2f}")

res = pd.DataFrame(rows)
res.to_csv(FIG / "paper_window_horizon.csv", index=False)

# consistency with paper_window.py (h=4 row)
pw = FIG / "paper_window.csv"
if pw.exists():
    m = pd.read_csv(pw).merge(res[res.H == 4], on=["emission", "w"], suffixes=("_ref", ""))
    diff = max(float((m[f"{c}_ref"] - m[c]).abs().max()) for c in ("acc", "flip"))
    print(f"\nconsistency vs paper_window.csv (h=4, {len(m)} cells): max abs diff = {diff:.2e}")

# ---- quick-look heat maps (absolute values; the paper figure is built by build_latex.py) ----
wl = ["∞" if not np.isfinite(v) else f"{v:g}" for v in W_SWEEP_S]
fig, ax = plt.subplots(len(EMISSIONS), 2, figsize=(10, 4.2 * len(EMISSIONS)), squeeze=False)
for i, emis in enumerate(EMISSIONS):
    d = res[res.emission == emis]
    for j, (col, lbl, cmap) in enumerate([("acc", "balanced accuracy %", "viridis"),
                                          ("flip", "flip-rate %", "magma_r")]):
        M = d.pivot(index="H", columns="w", values=col).loc[HORIZONS, W_SWEEP_S].values
        im = ax[i, j].imshow(M, cmap=cmap, aspect="auto", origin="lower")
        for a_ in range(M.shape[0]):
            for b_ in range(M.shape[1]):
                ax[i, j].text(b_, a_, f"{M[a_, b_]:.1f}", ha="center", va="center", fontsize=7, color="w")
        ax[i, j].set_xticks(range(len(wl))); ax[i, j].set_xticklabels(wl)
        ax[i, j].set_yticks(range(len(HORIZONS))); ax[i, j].set_yticklabels(HORIZONS)
        ax[i, j].set_xlabel("filter window w (s)"); ax[i, j].set_ylabel("horizon h (s)")
        ax[i, j].set_title(f"{emis}: {lbl}"); plt.colorbar(im, ax=ax[i, j])
plt.tight_layout(); plt.savefig(FIG / "paper_window_horizon.png", dpi=130); plt.close()
print("saved figures/paper_window_horizon.csv and paper_window_horizon.png")
