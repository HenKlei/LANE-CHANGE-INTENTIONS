"""Detection -> anticipation via firing LEAD TIME (fixed model, eval-time lens).

Retraining per dead-zone conflates two effects (less positive signal near the
crossing vs. a shifted training distribution), so it is a poor read on
anticipation. Instead we train ONE model on the intention labels and ask, at
evaluation ONLY, HOW EARLY it commits to the correct lane-change side.

Protocol:
  * one GBM trained on the intention labels (change within TRAIN_H s);
  * a fixed operating point: the per-side score threshold tau is set so that only
    FA_TARGET of keep-lane tracks EVER fire (track-level false-alarm rate);
  * for each true lane change we take the FIRST frame (largest ttlc) at which the
    correct-side score crosses tau -> its lead time; a change never firing is a miss;
  * the anticipation curve is RECALL vs the required minimum lead d (swept at eval).

Comparing the per-frame GBM with the recursive filter (same GBM emission) shows
whether the filter commits earlier and holds the commitment. Clean data.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import (FPS, GBM_PARAMS, load_context, calib_eval_split, transition_matrix,
                            occlusion_setup, train_gbm, stack_windows)
from src.intention_filter import (scope_features, predict_proba_3class, fit_classifier,
                                  scaled_likelihood, filter_track)
from src.intention_eval import label_band, sample_instants

# ============================== CONFIG (adjustable) ==============================
TRAIN_H = 6.0                       # fixed training horizon (label: change within 6 s)
SCOPE = "compact"
W_S = 0.4                           # recursive-filter window
STACK_W_S = 0.4                     # window-stacked GBM baseline
FA_TARGET = 0.05                    # false-alarm rate on keep-lane tracks (track-level)
REQUIRED_LEADS = np.round(np.arange(0.0, TRAIN_H + 1e-9, 0.25), 2)   # eval-time sweep
MAX_KL_TRACKS = 3000                # keep-lane tracks sampled for the FA threshold
N_SEEDS = 3                         # seeds for the FA-track subsample (curve averaged)
CALIB_EVAL_SEED = 7
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
METHODS = ["per-frame GBM", "filter-GBM", "stacked-GBM"]
# ================================================================================

w = int(round(W_S * FPS))

print("building context ...")
ctx = load_context(fps=FPS)
feats = scope_features(SCOPE)
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
_, eval_keys = calib_eval_split(ctx, CALIB_EVAL_SEED)
n = len(ctx.df)
X = ctx.df[feats].values
occ = occlusion_setup(ctx, feats, eval_keys)   # slot maps for dropout-augmented GBM

# ---- one fixed model on the intention labels (no per-d relabelling) ----
y = label_band(ctx, 0.0, TRAIN_H)
tr, tl = sample_instants(ctx, train_subset, y, 0)
gbm = train_gbm(ctx, feats, tr, tl, augment=True, fill=occ.feat_mean, occ=occ)
sw = int(round(STACK_W_S * FPS))
gbm_stack = fit_classifier(stack_windows(ctx, tr, X, sw), tl, "gbm", GBM_PARAMS)  # clean (no stack-aug)
prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
A = transition_matrix(ctx, y)

# ---- per-frame scores over eval tracks: raw posterior + filtered belief ----
lc = [k for k in eval_keys if ctx.key_side[k] != 0]
kl_all = [k for k in eval_keys if ctx.key_side[k] == 0]
eval_idx = np.concatenate([ctx.g_idx[k] for k in lc + kl_all])

proba_full = np.zeros((n, 3)); ll_full = np.zeros((n, 3)); belief_full = np.zeros((n, 3))
proba_full[eval_idx] = predict_proba_3class(gbm, X[eval_idx])
ll_full[eval_idx] = scaled_likelihood(proba_full[eval_idx], prior)
stack_full = np.zeros((n, 3))
stack_full[eval_idx] = predict_proba_3class(gbm_stack, stack_windows(ctx, eval_idx, X, sw))
for k in lc + kl_all:                           # bounded-window filter per track
    idx = ctx.g_idx[k]
    belief_full[idx] = filter_track(ll_full[idx], A, w)

SCORES = {"per-frame GBM": proba_full, "filter-GBM": belief_full, "stacked-GBM": stack_full}


def lead_times(score, kl_tracks):
    """Per-LC lead time (s; -1 = miss) under two definitions, at FA_TARGET:
      first-touch  -- earliest frame the correct side crosses tau (a single spike
                      counts; lenient, rewards flicker);
      sustained    -- earliest frame from which the correct side stays above tau
                      through the crossing (the model must lock in and hold).
    Threshold tau is calibrated once (first-touch keep-lane FA = FA_TARGET) and
    reused for both, so the two curves are comparable."""
    kl_peak = np.array([score[ctx.g_idx[k]][:, 1:].max() for k in kl_tracks])
    tau = float(np.quantile(kl_peak, 1 - FA_TARGET))
    ft = np.empty(len(lc)); sus = np.empty(len(lc))
    for i, k in enumerate(lc):
        s = ctx.key_side[k]; idx = ctx.g_idx[k]
        ttlc = ctx.ttlc_f[idx]; pre = ttlc > 0
        comm = (score[idx, s] >= tau)[pre]                  # committed?, temporal order
        tpre = ttlc[pre]
        ft[i] = tpre[comm].max() / FPS if comm.any() else -1.0
        if len(comm) and comm[-1]:                          # committed at the crossing
            r = len(comm)
            while r - 1 >= 0 and comm[r - 1]:               # extend the trailing run
                r -= 1
            sus[i] = tpre[r] / FPS
        else:
            sus[i] = -1.0
    return tau, ft, sus


print(f"\n===== detection->anticipation (fixed model, {int(100*FA_TARGET)}% FA, "
      f"train h={TRAIN_H:g}s) =====")
rng = np.random.RandomState(0)
d1 = int(np.where(REQUIRED_LEADS == 1.0)[0][0])
METRICS = ["first-touch", "sustained"]
# curves[name][metric] = recall(%) vs REQUIRED_LEADS; med[name][metric] = median lead
curves = {name: {} for name in METHODS}
med = {name: {} for name in METHODS}
for name in METHODS:
    score = SCORES[name]
    acc = {m: [] for m in METRICS}; mlead = {m: [] for m in METRICS}
    for sd in range(N_SEEDS):
        kl = ([kl_all[j] for j in rng.choice(len(kl_all), MAX_KL_TRACKS, replace=False)]
              if len(kl_all) > MAX_KL_TRACKS else kl_all)
        tau, ft, sus = lead_times(score, kl)
        for m, leads in (("first-touch", ft), ("sustained", sus)):
            acc[m].append([(leads >= d).mean() for d in REQUIRED_LEADS])
            mlead[m].append(np.median(leads[leads >= 0]) if (leads >= 0).any() else np.nan)
    for m in METRICS:
        curves[name][m] = 100 * np.mean(acc[m], axis=0)
        med[name][m] = np.nanmean(mlead[m])
    print(f"  {name:<14} "
          + "  ".join(f"{m}: recall@1s={curves[name][m][d1]:.1f}% med={med[name][m]:.2f}s"
                      for m in METRICS))

rows = [dict(d=d, metric=m, **{name: curves[name][m][j] for name in METHODS})
        for m in METRICS for j, d in enumerate(REQUIRED_LEADS)]
pd.DataFrame(rows).to_csv(FIG / "lead_sweep.csv", index=False)

# ---- figure (pgfplots version built by build_latex.py) ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, m in zip(ax, METRICS):
    for name in METHODS:
        a.plot(REQUIRED_LEADS, curves[name][m], "o-", label=name)
    a.set_xlabel("required minimum lead $d$ (s)"); a.set_title(m)
ax[0].set_ylabel("lane-change recall %"); ax[1].legend()
plt.tight_layout(); plt.savefig(FIG / "min_lead_sweep.png", dpi=130); plt.close()
print("\nsaved figures/min_lead_sweep.png and figures/lead_sweep.csv")
