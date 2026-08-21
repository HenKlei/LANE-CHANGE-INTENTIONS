"""Paper section 4.3 -- calibration of the recursive intention filter.

We calibrate the filter's OUTPUT belief b_t = P(I_t | O_1:t) directly (not the
per-frame emission -- recalibrating the emission would feed back through the
filter and change the belief; the belief is what we report). Calibration method:

  * inductive Venn-ABERS  -- one-vs-rest per class + normalisation, giving a
    distribution-free calibration guarantee (approximate here) plus a per-class
    probability interval (second-order uncertainty). This is the go-to method; we
    report it alone to keep the presentation clean.

To approach Venn-ABERS's exchangeability assumption we build the calibration and
evaluation sets as ONE random in-band frame per track (≈ iid across vehicles),
balanced K=L=R, from disjoint track halves of the held-out test split.

Reports ECE(raw belief) vs ECE(VA) -- both binary P(change) and classwise (mean
one-vs-rest) -- accuracy, reliability curves, and the mean VA interval width.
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
from src.experiment import (FPS, GBM_PARAMS, load_context, calib_eval_split, transition_matrix,
                            occlusion_setup, train_gbm)
from src.intention_filter import scope_features, predict_proba_3class, scaled_likelihood
from src.intention_eval import (label_band, sample_instants, sample_balanced_instants,
                                 ece_pchange, classwise_ece, beliefs_at)
from src.calibration import (venn_abers_multiclass, calibrate_multiclass,
                             isotonic_binary, beta_binary)
from src.feature_reduction import GenerativeGMM

# ============================== CONFIG (adjustable) ==============================
REF_H = 4
W_S = 0.4
MODELS = ["gmm", "gbm"]                     # gmm(compact) is primary; gbm(compact) secondary
CAL_METHODS = ["raw", "isotonic", "beta", "va"]   # raw belief + 3 calibrators (shared OvR)
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
TRANSITION_ALPHA = 1.0
CALIB_EVAL_SEED = 7                        # same split as paper_robustness.py
N_SEEDS = 3
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
# ================================================================================

w = int(round(W_S * FPS))

print("building context ...")
ctx = load_context(fps=FPS)
feats = scope_features("compact")
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
calib_keys, eval_keys = calib_eval_split(ctx, CALIB_EVAL_SEED)
test_idx = np.concatenate([ctx.g_idx[k] for k in calib_keys + eval_keys]); n = len(ctx.df)

y = label_band(ctx, 0.0, REF_H)
tr, tl = sample_instants(ctx, train_subset, y, 0)
Xtr = ctx.df.loc[tr, feats].values
occ = occlusion_setup(ctx, feats, eval_keys)   # slot maps for dropout-augmented GBM
prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
A = transition_matrix(ctx, y, TRANSITION_ALPHA)

X_test = ctx.df[feats].values[test_idx]
models = {}
if "gmm" in MODELS:
    gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(Xtr, tl)
    ll = np.zeros((n, 3)); ll[test_idx] = gmm.likelihood(X_test)
    models["gmm"] = ll
if "gbm" in MODELS:
    gbm = train_gbm(ctx, feats, tr, tl, augment=True, fill=occ.feat_mean, occ=occ)
    ll = np.zeros((n, 3)); ll[test_idx] = scaled_likelihood(predict_proba_3class(gbm, X_test), prior)
    models["gbm"] = ll

dummy = np.zeros((n, 3))


def reliability_bins(pchange, ychange, nb=10):
    """Per-bin (mean predicted P(change), observed frequency, mass) using EQUAL-MASS
    (quantile) bins -- each point summarises the same number of test cases. This
    avoids empty bins when the score is bimodal (the raw belief piles near 0 and 1,
    which equal-width bins would collapse to only ~2 points)."""
    order = np.argsort(pchange)
    pc, yc = np.asarray(pchange)[order], np.asarray(ychange)[order]
    out = []
    for g in np.array_split(np.arange(len(pc)), nb):
        if len(g) > 5:
            out.append((pc[g].mean(), yc[g].mean(), len(g) / len(pc)))
    return out


def reliability(pchange, ychange, nb=10):
    b = reliability_bins(pchange, ychange, nb)
    return [x for x, _, _ in b], [y for _, y, _ in b]


rows = []
reli_rows = []                          # long: model, method, pred, obs (reliability diagram)
for name in MODELS:
    ll_full = models[name]
    per = {m: {"acc": [], "epc": [], "ecw": []} for m in CAL_METHODS}
    widths = []
    pool = {m: {"pc": [], "y": []} for m in CAL_METHODS}
    for sd in range(N_SEEDS):
        cr, cl = sample_balanced_instants(ctx, calib_keys, y, 300 + sd)
        er, el = sample_balanced_instants(ctx, eval_keys, y, 400 + sd)
        b_cal = beliefs_at(ctx, cr, w, dummy, ll_full, A, None)
        b_eval = beliefs_at(ctx, er, w, dummy, ll_full, A, None)
        p_va, p_lo, p_hi = venn_abers_multiclass(b_cal, cl, b_eval)
        preds = {"raw": b_eval,                     # all calibrators share calibrate_multiclass
                 "isotonic": calibrate_multiclass(isotonic_binary, b_cal, cl, b_eval),
                 "beta": calibrate_multiclass(beta_binary, b_cal, cl, b_eval),
                 "va": p_va}
        yc = (el != 0).astype(int)
        for m in CAL_METHODS:
            bb = preds[m]
            per[m]["acc"].append(accuracy_score(el, bb.argmax(1)))
            per[m]["epc"].append(ece_pchange(1 - bb[:, 0], yc))
            per[m]["ecw"].append(classwise_ece(bb, el))
            pool[m]["pc"].append(1 - bb[:, 0]); pool[m]["y"].append(yc)
        widths.append(float(np.mean(p_hi[:, 0] - p_lo[:, 0])))     # VA P(change) interval width
    for m in CAL_METHODS:
        pc = np.concatenate(pool[m]["pc"]); yy = np.concatenate(pool[m]["y"])
        for pred, obs, _ in reliability_bins(pc, yy):
            reli_rows.append(dict(model=name, method=m, pred=pred, obs=obs))
        rows.append(dict(model=name, method=m, acc=100 * np.mean(per[m]["acc"]),
                         ece_pc=np.mean(per[m]["epc"]), ece_cw=np.mean(per[m]["ecw"]),
                         va_width=float(np.mean(widths)) if m == "va" else np.nan))

res = pd.DataFrame(rows)
reli_df = pd.DataFrame(reli_rows)
print(f"\n===== CALIBRATION of the belief (compact, h={REF_H}s, w={W_S}s) =====")
print(f"{'model':<5} {'method':<9} | {'acc':>6} | {'ECE pc':>7} | {'ECE cw':>7} | VA width")
for _, r in res.iterrows():
    wtxt = f"{r.va_width:.3f}" if r.method == "va" else "   -- "
    print(f"{r.model:<5} {r.method:<9} | {r.acc:6.1f} | {r.ece_pc:7.3f} | {r.ece_cw:7.3f} | {wtxt}")
res.to_csv(FIG / "paper_calibration.csv", index=False)
reli_df.to_csv(FIG / "paper_calibration_reliability.csv", index=False)

# reliability figure (matplotlib; pgfplots version built by build_latex.py)
fig, axes = plt.subplots(1, len(MODELS), figsize=(5.2 * len(MODELS), 5), squeeze=False)
for ci, name in enumerate(MODELS):
    ax = axes[0, ci]; ax.plot([0, 1], [0, 1], "k--", alpha=.5)
    for m in CAL_METHODS:
        g = reli_df[(reli_df.model == name) & (reli_df.method == m)]
        ax.plot(g.pred, g.obs, "o-", label=m)
    ax.set_xlabel("predicted P(change)"); ax.set_ylabel("observed frequency")
    ax.set_title(f"{name.upper()}(compact) belief"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "paper_calibration.png", dpi=130); plt.close()
print("\nsaved figures/paper_calibration.png and paper_calibration.csv")
