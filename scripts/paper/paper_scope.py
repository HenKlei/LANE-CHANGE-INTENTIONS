"""Feature-scope study: GMM dimensionality tolerance + scope-vs-horizon value.

MI/mRMR selection did not beat the hand-crafted `compact` set, so we stick to
carefully-developed scopes and ask three things directly:

  1. Up to which OBSERVATION-VECTOR SIZE does the generative GMM stay healthy?
     -> sweep nested scopes 4 -> 16 -> 20 -> 28 and watch clean accuracy and
     the per-class covariance condition number.
  2. Which features matter WHEN?  Compare kinematics-only vs compact vs full across
     prediction horizons.  Hypothesis: kinematics dominate at short horizons;
     surrounding features grow more important as the horizon lengthens.

Clean data only (no dropout); per-frame prediction at balanced protocol-A instants
(the filter is an orthogonal axis studied elsewhere). For Table 1 (comparison with
TN2) the same instants are additionally scored by the recursive Bayesian filter with
window W_S (columns *_filt_acc, plain accuracy); the per-frame columns are unchanged.  Both the generative GMM and
the discriminative GBM are reported so the GMM's dimensionality limit is visible
against a model that is indifferent to it.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment import (FPS, GBM_PARAMS, load_context, calib_eval_split, occlusion_setup,
                            train_gbm, transition_matrix)
from src.preprocessing import NEIGHBOR_SLOTS
from src.intention_filter import (KIN, scope_features, predict_proba_3class, scaled_likelihood,
                                  windowed_beliefs)
from src.intention_eval import label_band, sample_instants
from src.feature_reduction import GenerativeGMM, class_conditioning

# ============================== CONFIG (adjustable) ==============================
HORIZONS = [1, 2, 3, 4, 5, 6]
REF_H = 4                           # horizon for the size / conditioning figure
N_SEEDS = 3
W_S = 0.4                           # recursive-filter window for the filtered columns (Table 1)
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
# ================================================================================


def sur(slots, quals=("dx", "dv")):
    return [f"{s}_{q}" for s in slots for q in quals]


# nested-by-size scopes (carefully developed, not auto-selected)
SCOPES = {
    "kinematics": KIN,                                          # 4
    "compact": scope_features("compact"),                       # 16 (default; symmetric lead+follower)
    "full_cont": KIN + sur(NEIGHBOR_SLOTS),                     # 20 (all slots, no flags)
    "full(+present)": scope_features("full"),                   # 28 (+present flags)
}

w = int(round(W_S * FPS))

print("building context ...")
ctx = load_context(fps=FPS)
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
_, eval_keys = calib_eval_split(ctx)          # shared held-out eval half (comparable across scripts)


_OCC = {}   # per-scope occlusion setups, cached across horizons


def eval_scope(H, feats):
    """Clean per-frame balanced accuracy of GMM and GBM at balanced test instants,
    averaged over N_SEEDS; plus the GMM's max per-class covariance condition #."""
    y = label_band(ctx, 0.0, H)
    tr_rows, tr_lab = sample_instants(ctx, train_subset, y, 0)
    Xtr = ctx.df.loc[tr_rows, feats].values
    gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(Xtr, tr_lab)
    key = tuple(feats)
    if key not in _OCC:
        _OCC[key] = occlusion_setup(ctx, feats, eval_keys)   # per-scope slot maps (cached)
    occ = _OCC[key]
    gbm = train_gbm(ctx, feats, tr_rows, tr_lab, augment=True, fill=occ.feat_mean, occ=occ)
    prior = np.array([(tr_lab == c).mean() for c in (0, 1, 2)])
    A = transition_matrix(ctx, y)
    accg, accb, pag, pab = [], [], [], []   # balanced (g,b) + plain accuracy (g,b), per-frame
    fpg, fpb = [], []                       # plain accuracy of the recursive filter (Table 1)
    for sd in range(N_SEEDS):
        te, tl = sample_instants(ctx, eval_keys, y, 400 + sd)
        Xte = ctx.df.loc[te, feats].values
        pg = gmm.posterior(Xte).argmax(1)
        pb = predict_proba_3class(gbm, Xte).argmax(1)
        accg.append(balanced_accuracy_score(tl, pg)); accb.append(balanced_accuracy_score(tl, pb))
        pag.append(accuracy_score(tl, pg)); pab.append(accuracy_score(tl, pb))
        # recursive filter: emissions on the window frames of each instant only
        pos = ctx.pos_in_track[te]
        win = np.unique(np.concatenate([np.arange(g - min(p, w - 1), g + 1) for g, p in zip(te, pos)]))
        Xw = ctx.df.loc[win, feats].values
        llg = np.zeros((len(ctx.df), 3)); llg[win] = gmm.likelihood(Xw)
        llb = np.zeros((len(ctx.df), 3)); llb[win] = scaled_likelihood(predict_proba_3class(gbm, Xw), prior)
        qg = windowed_beliefs(llg, te, pos, w, A).argmax(1)
        qb = windowed_beliefs(llb, te, pos, w, A).argmax(1)
        fpg.append(accuracy_score(tl, qg)); fpb.append(accuracy_score(tl, qb))
    m = lambda v: 100 * np.mean(v)
    return (m(accg), m(accb), max(class_conditioning(gmm).values()), m(pag), m(pab),
            m(fpg), m(fpb))


# ---- run the scope x horizon grid ----
rows = []
for H in HORIZONS:
    print(f"\n--- horizon h={H}s ---")
    print(f"  {'scope':<16} {'dim':>3} | {'GMM acc':>7} {'GBM acc':>7} | {'GMM maxcond':>11}")
    for name, feats in SCOPES.items():
        ag, ab, cond, ag_acc, ab_acc, fg_acc, fb_acc = eval_scope(H, feats)
        rows.append(dict(H=H, scope=name, dim=len(feats), gmm=ag, gbm=ab, cond=cond,
                         gmm_acc=ag_acc, gbm_acc=ab_acc,
                         gmm_filt_acc=fg_acc, gbm_filt_acc=fb_acc))
        print(f"  {name:<16} {len(feats):>3} | {ag:>7.1f} {ab:>7.1f} | {cond:>11.0f}"
              f"   (filter w={W_S}s, plain acc: {fg_acc:.1f} {fb_acc:.1f})")

res = pd.DataFrame(rows)
res.to_csv(FIG / "scope_horizon.csv", index=False)

# surround value vs horizon (compact - kinematics), directly tests the hypothesis
print("\nsurround gain over kinematics (GMM balanced acc, pp):")
for H in HORIZONS:
    r = res[res.H == H].set_index("scope")
    print(f"  h={H}s: compact-kin={r.loc['compact','gmm']-r.loc['kinematics','gmm']:+.1f}"
          f"   full_cont-kin={r.loc['full_cont','gmm']-r.loc['kinematics','gmm']:+.1f}")

# ---- figure 1: accuracy vs horizon, one line per scope (GMM and GBM panels) ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for model, ax in zip(("gmm", "gbm"), axes):
    for name in SCOPES:
        sub = res[res.scope == name].sort_values("H")
        ax.plot(sub.H, sub[model], "o-", label=name)
    ax.set_xlabel("prediction horizon h (s)"); ax.set_ylabel("balanced accuracy %")
    ax.set_title(f"{model.upper()}: scope vs horizon"); ax.legend(fontsize=8)
fig.suptitle("Feature scope value across prediction horizons (clean, per-frame)")
plt.tight_layout(); plt.savefig(FIG / "scope_horizon.png", dpi=130); plt.close()

# ---- figure 2: GMM accuracy + covariance conditioning vs feature-set size (REF_H) ----
sub = res[res.H == REF_H].sort_values("dim")
fig, ax1 = plt.subplots(figsize=(7, 4.8))
ax1.plot(sub.dim, sub.gmm, "D-", color="tab:blue", label="GMM balanced acc %")
ax1.plot(sub.dim, sub.gbm, "o--", color="tab:green", label="GBM balanced acc %")
ax1.set_xlabel("observation-vector size (# features)"); ax1.set_ylabel("balanced accuracy %")
ax2 = ax1.twinx()
ax2.plot(sub.dim, sub.cond, "s:", color="tab:red", label="GMM max cond #")
ax2.set_yscale("log"); ax2.set_ylabel("GMM covariance condition # (log)")
for _, r in sub.iterrows():
    ax1.annotate(r.scope, (r.dim, r.gmm), fontsize=7, xytext=(0, 6),
                 textcoords="offset points", ha="center")
l1, la1 = ax1.get_legend_handles_labels(); l2, la2 = ax2.get_legend_handles_labels()
ax1.legend(l1 + l2, la1 + la2, fontsize=8, loc="lower left")
plt.title(f"GMM dimensionality tolerance (h={REF_H}s)")
plt.tight_layout(); plt.savefig(FIG / "gmm_dimension.png", dpi=130); plt.close()

print("\nsaved figures/scope_horizon.* and figures/gmm_dimension.*")
