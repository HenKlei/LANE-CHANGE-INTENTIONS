"""Revision: under which conditions do the predictions fail?

Reviewer request: an analysis of the conditions under which predictions fail, to
expose the limitations of the approach.

Setting: paper default (compact-16, h = REF_H, w = W_S, clean), filter-GBM (mean-fill
dropout-augmented, as in paper_window.py) and filter-GMM. The balanced evaluation
instants of the N_SEEDS samplings (as in all balanced experiments) are pooled and
every instant is annotated with
  * the error type: missed lane change (L/R -> K), wrong side (L <-> R),
    false alarm (K -> L/R);
  * time to the lane change and time relative to the onset of the lateral motion
    (src.anticipation.lateral_onset) for lane-change instants;
  * |v_y| of the subject vehicle.
The table tab:failures (t9_failures.tex) is built from the per-instant CSV by
scripts/paper/build_latex.py (table_failures); this script prints the same subsets.

Output: figures/paper_failures_instants.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import (FPS, load_context, calib_eval_split, transition_matrix,
                            occlusion_setup, train_gbm)
from src.intention_filter import (scope_features, predict_proba_3class, scaled_likelihood,
                                  windowed_beliefs)
from src.intention_eval import label_band, sample_instants, sample_balanced_instants
from src.feature_reduction import GenerativeGMM
from src.anticipation import lateral_onset

# ============================== CONFIG (adjustable) ==============================
REF_H = 4
W_S = 0.4
N_SEEDS = 3
ONSET_THR = 0.2
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
CALIB_EVAL_SEED = 7
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
# ================================================================================

w = int(round(W_S * FPS))
print("building context ...")
ctx = load_context(fps=FPS)
feats = scope_features("compact")
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
_, eval_keys = calib_eval_split(ctx, CALIB_EVAL_SEED)
n = len(ctx.df); df = ctx.df
X = df[feats].values
occ = occlusion_setup(ctx, feats, eval_keys)
eval_idx = np.concatenate([ctx.g_idx[k] for k in eval_keys])

y = label_band(ctx, 0.0, REF_H)
tr, tl = sample_instants(ctx, train_subset, y, 0)
prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
A = transition_matrix(ctx, y)
gbm = train_gbm(ctx, feats, tr, tl, augment=True, fill=occ.feat_mean, occ=occ)
gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(X[tr], tl)
LL = {"filter-GBM": np.zeros((n, 3)), "filter-GMM": np.zeros((n, 3))}
LL["filter-GBM"][eval_idx] = scaled_likelihood(predict_proba_3class(gbm, X[eval_idx]), prior)
LL["filter-GMM"][eval_idx] = gmm.likelihood(X[eval_idx])

tto, _ = lateral_onset(df, FPS, ONSET_THR)
ttlc = ctx.ttlc_f / FPS
vy = df["vy"].values

recs = []
for sd in range(N_SEEDS):
    er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + sd)
    for m, ll in LL.items():
        b = windowed_beliefs(ll, er, ctx.pos_in_track[er], w, A)
        pred = b.argmax(1)
        for g, t, p, bb in zip(er, el, pred, b):
            recs.append(dict(model=m, seed=sd, row=g, true=t, pred=p, p_change=1 - bb[0],
                             ttlc=ttlc[g] if t else np.nan, tto=tto[g] if t else np.nan,
                             abs_vy=abs(vy[g])))
D = pd.DataFrame(recs)
D["error"] = np.select([(D.true != 0) & (D.pred == 0), (D.true != 0) & (D.pred != 0) & (D.pred != D.true),
                        (D.true == 0) & (D.pred != 0)], ["missed", "wrong side", "false alarm"], "correct")
D.to_csv(FIG / "paper_failures_instants.csv", index=False)


def report(title, sub, groups):
    print(f"\n  -- {title} --")
    for name, mask in groups:
        for m in LL:
            s = sub[(sub.model == m) & mask(sub)]
            if len(s):
                print(f"    {name:<28} {m:<11} n={len(s):4d}  error={100 * np.mean(s.error != 'correct'):5.1f}%")


print(f"\n===== failure analysis (h={REF_H}s, w={W_S}s, clean, {N_SEEDS} balanced samplings pooled) =====")
for m in LL:
    s = D[D.model == m]
    print(f"  {m}: overall error {100 * np.mean(s.error != 'correct'):.1f}%  -> "
          + ", ".join(f"{e} {100 * np.mean(s.error == e):.1f}%" for e in ("missed", "wrong side", "false alarm")))
LC = D[D.true != 0]; K = D[D.true == 0]
report("lane changes by time to the lane change", LC,
       [("ttlc <= 2 s", lambda s: s.ttlc <= 2), ("ttlc in (2,3] s", lambda s: (s.ttlc > 2) & (s.ttlc <= 3)),
        ("ttlc in (3,4] s", lambda s: s.ttlc > 3)])
report("lane changes by onset of the lateral motion", LC,
       [("after onset", lambda s: s.tto <= 0), ("<=1 s before onset", lambda s: (s.tto > 0) & (s.tto <= 1)),
        (">1 s before onset", lambda s: s.tto > 1)])
report("lane changes before the onset by side", LC,
       [("left, before onset", lambda s: (s.true == 1) & (s.tto > 0)),
        ("right, before onset", lambda s: (s.true == 2) & (s.tto > 0))])
report("lane keeping by |v_y|", K,
       [("|v_y| < 0.2 m/s", lambda s: s.abs_vy < 0.2), ("|v_y| >= 0.2 m/s", lambda s: s.abs_vy >= 0.2)])
print("\nsaved figures/paper_failures_instants.csv")
