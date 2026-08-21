"""Runtime — training vs streaming inference, with Venn-ABERS as a separate cost.

Training: time to fit each model on the balanced training instants (compact-16). The
discriminative GBM emission is dropout-AUGMENTED (as deployed under occlusion, so its
train cost reflects the ~(1+n_aug)x data); the GMM is clean-trained (marginalisation)
and the stacked-GBM baseline is clean-trained (deployed clean; no window-stack aug).
Inference: time to produce predictions over the held-out eval frames = per-frame
emission + the recursive filter's streaming O(1)/frame update (forward_filter);
reported as total and as ms/frame (25 fps -> a 40 ms/frame real-time budget).
Venn-ABERS: reported separately -- inductive one-vs-rest calibrate+predict, whose
per-test-point isotonic fit is a different cost class from a forward pass.

Single-thread wall-clock on the current machine; treat as relative, not absolute.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import (FPS, GBM_PARAMS, Timer, load_context, calib_eval_split,
                            transition_matrix, stack_windows, occlusion_setup, train_gbm)
from src.intention_filter import (scope_features, fit_classifier, predict_proba_3class,
                                  scaled_likelihood, forward_filter)
from src.intention_eval import label_band, sample_instants, sample_balanced_instants, beliefs_at
from src.feature_reduction import GenerativeGMM
from src.calibration import venn_abers_multiclass

# ============================== CONFIG (adjustable) ==============================
REF_H = 4
W_S = 0.4
STACK_W_S = 0.4
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
N_AUG = 3
AUG_MAX_RATE = 0.8
FIG = ROOT / "figures"
# ================================================================================

w = int(round(W_S * FPS)); sw = int(round(STACK_W_S * FPS))

print("building context ...")
ctx = load_context()
feats = scope_features("compact")
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
calib_keys, eval_keys = calib_eval_split(ctx)
n = len(ctx.df)
X_full = ctx.df[feats].values
eval_idx = np.concatenate([ctx.g_idx[k] for k in eval_keys]); n_eval = len(eval_idx)
X_eval = X_full[eval_idx]
occ = occlusion_setup(ctx, feats, eval_keys)   # slot maps for dropout-augmented GBM training

y = label_band(ctx, 0.0, REF_H)
tr, tl = sample_instants(ctx, train_subset, y, 0)
Xtr = ctx.df.loc[tr, feats].values
prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
A = transition_matrix(ctx, y)


def stream_filter(ll_eval):
    """Run the streaming O(1)/frame filter over every eval track (timing only)."""
    off = 0
    for k in eval_keys:
        L = len(ctx.g_idx[k]); forward_filter(ll_eval[off:off + L], A); off += L


rows = []

# ---- filter-GMM ----
with Timer() as t:
    gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(Xtr, tl)
tr_s = t.dt
with Timer() as t:
    stream_filter(gmm.likelihood(X_eval))
rows.append(("filter-GMM", tr_s, t.dt))

# ---- filter-GBM (scaled-likelihood emission; dropout-augmented, as deployed) ----
with Timer() as t:
    gbm = train_gbm(ctx, feats, tr, tl, augment=True, fill=occ.feat_mean,
                    occ=occ, n_aug=N_AUG, max_rate=AUG_MAX_RATE)
tr_s = t.dt
with Timer() as t:
    stream_filter(scaled_likelihood(predict_proba_3class(gbm, X_eval), prior))
rows.append(("filter-GBM", tr_s, t.dt))

# ---- stacked-GBM (no filter; per-frame, includes window stacking) ----
with Timer() as t:
    sgbm = fit_classifier(stack_windows(ctx, tr, X_full, sw), tl, "gbm", GBM_PARAMS)
tr_s = t.dt
with Timer() as t:
    predict_proba_3class(sgbm, stack_windows(ctx, eval_idx, X_full, sw))
rows.append(("stacked-GBM", tr_s, t.dt))

print(f"\n===== runtime (compact, h={REF_H}s; eval frames = {n_eval}) =====")
print(f"  {'method':<12} {'train (s)':>10} {'inference (s)':>14} {'inference (ms/frame)':>21}")
out = []
for name, tr_s, inf_s in rows:
    ms = 1000 * inf_s / n_eval
    print(f"  {name:<12} {tr_s:>10.2f} {inf_s:>14.2f} {ms:>21.4f}")
    out.append(dict(method=name, train_s=tr_s, inference_s=inf_s, inference_ms_per_frame=ms))

# ---- Venn-ABERS (separate cost class) ----
test_idx = np.concatenate([ctx.g_idx[k] for k in calib_keys + eval_keys])
ll_full = np.zeros((n, 3)); ll_full[test_idx] = gmm.likelihood(X_full[test_idx])
cr, cl = sample_balanced_instants(ctx, calib_keys, y, 300)
er, el = sample_balanced_instants(ctx, eval_keys, y, 400)
dummy = np.zeros((n, 3))
b_cal = beliefs_at(ctx, cr, w, dummy, ll_full, A, None)
b_eval = beliefs_at(ctx, er, w, dummy, ll_full, A, None)
with Timer() as t:
    venn_abers_multiclass(b_cal, cl, b_eval)
va_s = t.dt
print(f"\nVenn-ABERS (inductive OvR) calibrate+predict: {va_s:.2f} s "
      f"for {len(cl)} calibration + {len(el)} test points "
      f"({1000 * va_s / len(el):.2f} ms/test point)")
out.append(dict(method="Venn-ABERS (calib+predict)", train_s=np.nan,
                inference_s=va_s, inference_ms_per_frame=1000 * va_s / len(el)))

pd.DataFrame(out).to_csv(FIG / "paper_runtime.csv", index=False)
print("\nsaved figures/paper_runtime.csv")
