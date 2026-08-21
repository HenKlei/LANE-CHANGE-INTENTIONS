"""Filter window under occlusion: WHEN does the memory w actually matter?

The clean window sweep (paper_window.py) shows w is a consistency knob, not an
accuracy one -- but that is because kinematics are NEVER dropped, so the emission
always keeps live ego signal and there is no real gap to bridge. Here we sweep the
window w (0 = raw, inf = unbounded) under three regimes, GMM-marg emission:

  * clean               -- baseline;
  * neighbour dropout   -- high bursty neighbour occlusion; ego kinematics survive,
                           so the emission stays informative -> w should stay ~flat;
  * full blackout        -- the WHOLE observation (kinematics too) drops in bursts,
                           so the emission is uninformative during a burst and the
                           filter must carry the belief across it via the transition
                           dynamics -> a longer / unbounded window should now matter.

Balanced accuracy vs w, one line per regime (h=4s). This isolates the filter's
gap-bridging role, which only appears once there is a genuine gap (blackout).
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
                            occlusion_setup)
from src.intention_filter import scope_features
from src.intention_eval import label_band, sample_instants, sample_balanced_instants, beliefs_at
from src.feature_reduction import GenerativeGMM
from src.occlusion import column_drop, slot_dropout

# ============================== CONFIG (adjustable) ==============================
REF_H = 4
W_SWEEP_S = [0.0, 0.2, 0.4, 0.8, 1.6, 3.2, np.inf]   # filter window (0=raw, inf=unbounded)
RHO_NEIGHBOUR = 0.8                              # high neighbour-dropout rate (bursty)
RHO_BLACKOUT = 0.5                               # full-frame blackout rate (bursty)
BURST_LEN_S = 1.0
SCOPE = "compact"
N_SEEDS = 3
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
CALIB_EVAL_SEED = 7
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
REGIMES = ["clean", "neighbour", "blackout"]
# ================================================================================

burst_len = BURST_LEN_S * FPS

print("building context ...")
ctx = load_context(fps=FPS)
feats = scope_features(SCOPE)
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
_, eval_keys = calib_eval_split(ctx, CALIB_EVAL_SEED)
n = len(ctx.df)
X_full = ctx.df[feats].values

y = label_band(ctx, 0.0, REF_H)
tr, tl = sample_instants(ctx, train_subset, y, 0)
gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(X_full[tr], tl)
prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
A = transition_matrix(ctx, y)

occ = occlusion_setup(ctx, feats, eval_keys)
eval_idx, X_eval = occ.idx, occ.X
ll_clean = gmm.likelihood(X_eval)                # full emission (all present)


def emissions(seed):
    """Per-regime emission likelihood over eval frames for one dropout draw."""
    dcol = column_drop(slot_dropout(ctx.g_idx, eval_keys, len(occ.droppable), RHO_NEIGHBOUR,
                                    "bursty", 700 + seed, burst_len), occ.col_slots, occ.slot_pos)
    blk = slot_dropout(ctx.g_idx, eval_keys, 1, RHO_BLACKOUT,
                       "bursty", 800 + seed, burst_len)[:, 0].astype(bool)
    ll_blk = ll_clean.copy(); ll_blk[blk] = 1.0     # whole frame gone -> uniform emission
    return {"clean": ll_clean,
            "neighbour": gmm.likelihood_marginal(X_eval, ~dcol),
            "blackout": ll_blk}


print(f"\n===== filter window under occlusion (GMM-marg, h={REF_H}s) =====")
print(f"  {'w(s)':>5} | " + "  ".join(f"{r:>9}" for r in REGIMES))
curves = {r: {w: [] for w in W_SWEEP_S} for r in REGIMES}
for sd in range(N_SEEDS):
    ll = emissions(sd)
    er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + sd)
    for r in REGIMES:
        ll_full = np.zeros((n, 3)); ll_full[eval_idx] = ll[r]
        pm = ll[r] * prior; pm = pm / pm.sum(1, keepdims=True)
        proba_full = np.zeros((n, 3)); proba_full[eval_idx] = pm
        for w_s in W_SWEEP_S:
            w = n if not np.isfinite(w_s) else int(round(w_s * FPS))
            b = beliefs_at(ctx, er, w, proba_full, ll_full, A, None)
            curves[r][w_s].append(balanced_accuracy_score(el, b.argmax(1)))

rows = []
for w_s in W_SWEEP_S:
    row = {"w": w_s}
    for r in REGIMES:
        row[r] = 100 * np.mean(curves[r][w_s])
    rows.append(row)
    print(f"  {'inf' if not np.isfinite(w_s) else w_s:>5} | "
          + "  ".join(f"{row[r]:>9.1f}" for r in REGIMES))

pd.DataFrame(rows).to_csv(FIG / "paper_window_dropout.csv", index=False)

# ---- figure (pgfplots version built by build_latex.py) ----
res = pd.DataFrame(rows)
xs = list(range(len(W_SWEEP_S)))
wlabels = ["$\\infty$" if not np.isfinite(v) else f"{v:g}" for v in W_SWEEP_S]
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for r in REGIMES:
    ax.plot(xs, res[r].values, "o-", label=r)
ax.set_xticks(xs); ax.set_xticklabels(wlabels)
ax.set_xlabel("filter window w (s)"); ax.set_ylabel("balanced accuracy %")
ax.set_title(f"GMM-marg: window under occlusion (h={REF_H}s)"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "paper_window_dropout.png", dpi=130); plt.close()
print("\nsaved figures/paper_window_dropout.png and paper_window_dropout.csv")
