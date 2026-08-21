"""Temporal consistency: the recursive filter's genuine edge over per-frame models.

At comparable accuracy, a planner prefers a STABLE prediction stream. A window-
stacked GBM decides each frame independently and can flip spuriously; the recursive
Bayes filter carries a belief through the transition dynamics and is smoother. This
quantifies balanced accuracy AND the predicted-label FLIP RATE along whole test
tracks (clean data) for:

  stacked-GBM  : per-frame argmax of a window-stacked GBM (external baseline)
  filter-GBM   : recursive Bayes filter with the GBM emission (w = W_S)
  filter-GMM   : recursive Bayes filter with the generative GMM emission (w = W_S)

Expectation: similar balanced accuracy, but the filtered streams flip markedly less.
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
                            stack_windows, occlusion_setup, train_gbm)
from src.intention_filter import (scope_features, fit_classifier, predict_proba_3class,
                                  scaled_likelihood, filter_track)
from src.intention_eval import label_band, sample_instants, sample_balanced_instants, beliefs_at
from src.feature_reduction import GenerativeGMM

# ============================== CONFIG (adjustable) ==============================
REF_H = 4
W_S = 0.4                                    # filter window
STACK_W_S = 0.4                              # stacked-GBM window
N_FLIP_TRACKS = 400                          # test tracks sampled for the flip-rate estimate
N_SEEDS = 3
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
TRANSITION_ALPHA = 1.0
METHODS = ["stacked-GBM", "filter-GBM", "filter-GMM"]
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
# ================================================================================

w = int(round(W_S * FPS)); sw = int(round(STACK_W_S * FPS))

print("building context ...")
ctx = load_context(fps=FPS)
feats = scope_features("compact")
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
_, eval_keys = calib_eval_split(ctx)          # shared held-out eval half (comparable across scripts)
n = len(ctx.df)
X_full = ctx.df[feats].values

y = label_band(ctx, 0.0, REF_H)
tr, tl = sample_instants(ctx, train_subset, y, 0)
Xtr = ctx.df.loc[tr, feats].values
occ = occlusion_setup(ctx, feats, eval_keys)   # slot maps for dropout-augmented GBM
gbm = train_gbm(ctx, feats, tr, tl, augment=True, fill=occ.feat_mean, occ=occ)
gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(Xtr, tl)
prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
A = transition_matrix(ctx, y, TRANSITION_ALPHA)


def stack(rows, sw):
    return stack_windows(ctx, rows, X_full, sw)


gbm_stack = fit_classifier(stack(tr, sw), tl, "gbm", GBM_PARAMS)

rng = np.random.RandomState(0)
flip_tracks = [eval_keys[i] for i in
               rng.choice(len(eval_keys), min(N_FLIP_TRACKS, len(eval_keys)), replace=False)]
flip_frames = np.concatenate([ctx.g_idx[k] for k in flip_tracks])
lens = [len(ctx.g_idx[k]) for k in flip_tracks]

# per-frame predictions along the sampled tracks (clean)
proba_gbm = predict_proba_3class(gbm, X_full[flip_frames])
proba_stack = predict_proba_3class(gbm_stack, stack(flip_frames, sw))
ll_gbm = scaled_likelihood(proba_gbm, prior)
ll_gmm = gmm.likelihood(X_full[flip_frames])


def flip_of(pred_stream):
    fr, off = [], 0
    for L in lens:
        p = pred_stream[off:off + L]; off += L
        if L > 1:
            fr.append(np.mean(p[1:] != p[:-1]))
    return 100 * float(np.mean(fr))


def per_frame_preds():
    preds = {"stacked-GBM": proba_stack.argmax(1)}
    fb = np.empty(len(flip_frames), int); fg = np.empty(len(flip_frames), int); off = 0
    for L in lens:
        seg = slice(off, off + L); off += L
        fb[seg] = filter_track(ll_gbm[seg], A, w, None).argmax(1)
        fg[seg] = filter_track(ll_gmm[seg], A, w, None).argmax(1)
    preds["filter-GBM"] = fb; preds["filter-GMM"] = fg
    return preds


flips = {m: flip_of(p) for m, p in per_frame_preds().items()}

# ---- balanced accuracy at instants, with full-track emissions over test tracks ----
test_idx = np.concatenate([ctx.g_idx[k] for k in eval_keys])
llg_full = np.zeros((n, 3)); llg_full[test_idx] = gmm.likelihood(X_full[test_idx])
llb_full = np.zeros((n, 3)); llb_full[test_idx] = scaled_likelihood(predict_proba_3class(gbm, X_full[test_idx]), prior)
dummy = np.zeros((n, 3))
accs = {m: [] for m in METHODS}
for sd in range(N_SEEDS):
    er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + sd)
    accs["stacked-GBM"].append(balanced_accuracy_score(el, predict_proba_3class(gbm_stack, stack(er, sw)).argmax(1)))
    accs["filter-GBM"].append(balanced_accuracy_score(el, beliefs_at(ctx, er, w, dummy, llb_full, A, None).argmax(1)))
    accs["filter-GMM"].append(balanced_accuracy_score(el, beliefs_at(ctx, er, w, dummy, llg_full, A, None).argmax(1)))

print(f"\n===== temporal consistency (compact, h={REF_H}s, clean) =====")
print(f"  {'method':<13} {'bal-acc%':>9} {'flip-rate%':>11}")
rows = []
for m in METHODS:
    a = 100 * np.mean(accs[m])
    print(f"  {m:<13} {a:>9.1f} {flips[m]:>11.3f}")
    rows.append(dict(method=m, bal_acc=a, flip_rate=flips[m]))
pd.DataFrame(rows).to_csv(FIG / "paper_consistency.csv", index=False)

fig, ax = plt.subplots(figsize=(6.5, 4.6))
xs = [r["bal_acc"] for r in rows]; ys = [r["flip_rate"] for r in rows]
ax.scatter(xs, ys)
for r in rows:
    ax.annotate(r["method"], (r["bal_acc"], r["flip_rate"]), fontsize=8,
                xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("balanced accuracy %"); ax.set_ylabel("label flip rate % (lower = steadier)")
ax.set_title(f"Accuracy vs temporal consistency (h={REF_H}s, clean)")
plt.tight_layout(); plt.savefig(FIG / "paper_consistency.png", dpi=130); plt.close()
print("\nsaved figures/paper_consistency.png and paper_consistency.csv")
