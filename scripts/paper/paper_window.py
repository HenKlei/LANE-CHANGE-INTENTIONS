"""Recursive-filter WINDOW sweep: what does the bounded memory w buy?

One fixed model (compact-16, h=4, clean); sweep the filter window w. w=0 is the
raw per-frame classifier (filter off). Three views vs w, for both emissions
(filter-GMM and filter-GBM), so the effect is seen to be emission-agnostic:
  * balanced accuracy                 -- filtering should not cost accuracy;
  * label flip-rate                   -- temporal consistency (the win); shows
                                         where the 0.4 s default sits on the curve;
  * sustained anticipation recall @1s -- steadier lock-in with larger w (ties to
                                         the anticipation figure), at 5% keep-lane FA.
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
from src.experiment import (FPS, GBM_PARAMS, load_context, calib_eval_split, transition_matrix,
                            occlusion_setup, train_gbm)
from src.intention_filter import (scope_features, predict_proba_3class,
                                  scaled_likelihood, filter_track, forward_filter)
from src.intention_eval import (label_band, sample_instants, sample_balanced_instants,
                                beliefs_at)
from src.feature_reduction import GenerativeGMM

# ============================== CONFIG (adjustable) ==============================
REF_H = 4
W_SWEEP_S = [0.0, 0.2, 0.4, 0.8, 1.6, 3.2, np.inf]   # filter window (0=raw off, inf=unbounded)
SCOPE = "compact"
FA_TARGET = 0.05                                 # keep-lane FA for the anticipation panel
LEAD_S = 1.0                                     # required lead for sustained recall
N_FLIP_TRACKS = 400
MAX_KL_TRACKS = 1000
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
occ = occlusion_setup(ctx, feats, eval_keys)   # slot maps for dropout-augmented GBM

y = label_band(ctx, 0.0, REF_H)
tr, tl = sample_instants(ctx, train_subset, y, 0)
gbm = train_gbm(ctx, feats, tr, tl, augment=True, fill=occ.feat_mean, occ=occ)
gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(X[tr], tl)
prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
A = transition_matrix(ctx, y)

lc = [k for k in eval_keys if ctx.key_side[k] != 0]
kl_all = [k for k in eval_keys if ctx.key_side[k] == 0]
rng = np.random.RandomState(0)
kl_fa = ([kl_all[j] for j in rng.choice(len(kl_all), MAX_KL_TRACKS, replace=False)]
         if len(kl_all) > MAX_KL_TRACKS else kl_all)
need = list(dict.fromkeys(lc + kl_fa))                       # tracks for the flip-rate / FA stats
flip_tracks = [need[j] for j in rng.choice(len(need), min(N_FLIP_TRACKS, len(need)), replace=False)]
# emission/accuracy over ALL eval frames (the balanced-accuracy eval samples keep-lane instants
# from every eval track, so restricting the emission to `need` would leave uncovered instants
# defaulting to the keep-lane class and inflating accuracy -- see the window/window_dropout check)
eval_idx = np.concatenate([ctx.g_idx[k] for k in eval_keys])

# per-frame emission likelihood (filter input) + raw posterior (w=0 / accuracy)
LL = {"filter-GBM": np.zeros((n, 3)), "filter-GMM": np.zeros((n, 3))}
RAW = {"filter-GBM": np.zeros((n, 3)), "filter-GMM": np.zeros((n, 3))}
LL["filter-GBM"][eval_idx] = scaled_likelihood(predict_proba_3class(gbm, X[eval_idx]), prior)
RAW["filter-GBM"][eval_idx] = predict_proba_3class(gbm, X[eval_idx])
LL["filter-GMM"][eval_idx] = gmm.likelihood(X[eval_idx])
RAW["filter-GMM"][eval_idx] = gmm.posterior(X[eval_idx])


def flip_rate(streams):
    fr = []
    for k in flip_tracks:
        p = streams[k].argmax(1)
        if len(p) > 1:
            fr.append(np.mean(p[1:] != p[:-1]))
    return 100 * float(np.mean(fr))


def sustained_recall(streams, lead_s):
    """Fraction of lane changes whose correct-side commitment is held through the
    crossing with lead >= lead_s, at a FA_TARGET keep-lane false-alarm threshold."""
    tau = float(np.quantile([streams[k][:, 1:].max() for k in kl_fa], 1 - FA_TARGET))
    hit = 0
    for k in lc:
        s = ctx.key_side[k]; idx = ctx.g_idx[k]
        ttlc = ctx.ttlc_f[idx]; pre = ttlc > 0
        comm = (streams[k][:, s] >= tau)[pre]; tpre = ttlc[pre]
        if len(comm) and comm[-1]:
            r = len(comm)
            while r - 1 >= 0 and comm[r - 1]:
                r -= 1
            hit += tpre[r] / FPS >= lead_s
    return 100 * hit / len(lc)


print(f"\n===== filter-window sweep (compact, h={REF_H}s, clean; w=0 is filter off) =====")
print(f"  {'emission':<12} {'w(s)':>5} {'bal-acc%':>9} {'flip%':>7} {'sus-rec@1s%':>12}")
rows = []
for emis in EMISSIONS:
    for w_s in W_SWEEP_S:
        w = n if not np.isfinite(w_s) else int(round(w_s * FPS))   # inf -> full history
        if not np.isfinite(w_s):
            streams = {k: forward_filter(LL[emis][ctx.g_idx[k]], A) for k in need}
        elif w == 0:
            streams = {k: RAW[emis][ctx.g_idx[k]] for k in need}
        else:
            streams = {k: filter_track(LL[emis][ctx.g_idx[k]], A, w) for k in need}
        accs = []
        for sd in range(N_SEEDS):
            er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + sd)
            accs.append(balanced_accuracy_score(
                el, beliefs_at(ctx, er, w, RAW[emis], LL[emis], A, None).argmax(1)))
        acc, fr, rec = 100 * np.mean(accs), flip_rate(streams), sustained_recall(streams, LEAD_S)
        rows.append(dict(emission=emis, w=w_s, acc=acc, flip=fr, recall=rec))
        print(f"  {emis:<12} {w_s:>5} {acc:>9.1f} {fr:>7.2f} {rec:>12.1f}")

pd.DataFrame(rows).to_csv(FIG / "paper_window.csv", index=False)

# ---- figure (pgfplots version built by build_latex.py) ----
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
res = pd.DataFrame(rows)
xs = list(range(len(W_SWEEP_S)))
wlabels = ["$\\infty$" if not np.isfinite(v) else f"{v:g}" for v in W_SWEEP_S]
for a, (col, lbl) in zip(ax, [("acc", "balanced accuracy %"), ("flip", "label flip-rate %"),
                              ("recall", "sustained recall@1s %")]):
    for emis in EMISSIONS:
        a.plot(xs, res[res.emission == emis][col].values, "o-", label=emis)
    a.set_xticks(xs); a.set_xticklabels(wlabels)
    a.set_xlabel("filter window w (s)"); a.set_ylabel(lbl)
ax[2].legend()
plt.tight_layout(); plt.savefig(FIG / "paper_window.png", dpi=130); plt.close()
print("\nsaved figures/paper_window.png and figures/paper_window.csv")
