"""Revision: performance by TIME-TO-MANOEUVRE and relative to the ONSET of lateral motion.

Reviewer requests addressed (first review round):
  * report results per time-to-manoeuvre interval instead of a single number that
    mixes near-crossing instants (clear cues) with long-lead instants (weak cues);
  * the lane crossing (laneId switch) is not the onset of the manoeuvre -- how far
    can the framework anticipate BEFORE the lateral motion starts?

Protocol (clean data, compact-16 unless stated, filter window W_S):
  * models are trained exactly as in paper_window.py (GBM: mean-fill dropout-augmented;
    GMM: 3 components, clean) on the band label "change within H s", for each H in
    TRAIN_HS; kinematics-only variants are added for reference;
  * T1 (time to crossing): every pre-crossing frame of every evaluation lane-change
    track whose time-to-crossing lies in a bin is scored; the per-bin recall is the
    fraction of frames predicted as the correct side (averaged per track first, so
    every manoeuvre has equal weight). The keep-lane specificity (fraction of frames
    of keep-lane evaluation tracks predicted as K) is reported alongside, since a
    recall is only meaningful together with the false-alarm side;
  * T2 (time relative to onset): same, binned by the time before the onset of lateral
    motion (src.anticipation.lateral_onset, |v_y| towards the target lane >= ONSET_THR);
    restricted to frames inside the labelled band (time-to-crossing <= H);
  * T3 (commitment vs onset): track-level operating point with FA_TARGET keep-lane false
    alarms (as in the anticipation figure); share of lane changes whose sustained
    correct-side commitment starts before the onset of lateral motion.
T1 -> tab:ttm-crossing, T2 + T3 -> tab:ttm-onset (built by build_latex.py).

Outputs: figures/paper_ttm_{crossing,onset,commit}.csv and paper_ttm.png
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
                            occlusion_setup, train_gbm)
from src.intention_filter import (KIN, scope_features, predict_proba_3class, fit_classifier,
                                  scaled_likelihood, windowed_beliefs)
from src.intention_eval import label_band, sample_instants
from src.feature_reduction import GenerativeGMM
from src.anticipation import lateral_onset

# ============================== CONFIG (adjustable) ==============================
TRAIN_HS = [4, 6]                    # 4 = paper default, 6 = longest horizon considered
W_S = 0.4
SCOPE = "compact"
CROSS_BIN_S = 1.0                    # width of the time-to-crossing bins
ONSET_BINS = [(-np.inf, 0.0), (0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, np.inf)]  # time BEFORE onset
ONSET_THR = 0.2                      # m/s lateral velocity towards the target lane
FA_TARGET = 0.05
GMM_COMPONENTS = 3
GMM_REG_COVAR = 1e-2
CALIB_EVAL_SEED = 7
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
MODELS = ["filter-GBM", "filter-GMM", "filter-GBM-kin", "filter-GMM-kin"]
# ================================================================================

w = int(round(W_S * FPS))
print("building context ...")
ctx = load_context(fps=FPS)
feats = scope_features(SCOPE)
kin_idx = [feats.index(c) for c in KIN]
train_subset = [k for k in ctx.keys if k in ctx.train_keys]
_, eval_keys = calib_eval_split(ctx, CALIB_EVAL_SEED)
n = len(ctx.df)
X = ctx.df[feats].values
occ = occlusion_setup(ctx, feats, eval_keys)

lc = [k for k in eval_keys if ctx.key_side[k] != 0]
kl = [k for k in eval_keys if ctx.key_side[k] == 0]
eval_idx = np.concatenate([ctx.g_idx[k] for k in eval_keys])
tto_all, onset_lead_all = lateral_onset(ctx.df, FPS, ONSET_THR)
ttlc_s = ctx.ttlc_f / FPS
onset_leads = np.array([onset_lead_all[ctx.g_idx[k][0]] for k in lc])
# (statistics of the onset over all lane changes, as reported in the paper: paper_dataset.py)


def model_beliefs(H):
    """Per-frame beliefs (n,3) on the eval frames for every model at horizon H."""
    y = label_band(ctx, 0.0, H)
    tr, tl = sample_instants(ctx, train_subset, y, 0)
    prior = np.array([(tl == c).mean() for c in (0, 1, 2)])
    A = transition_matrix(ctx, y)
    gbm = train_gbm(ctx, feats, tr, tl, augment=True, fill=occ.feat_mean, occ=occ)
    gbm_kin = fit_classifier(X[tr][:, kin_idx], tl, "gbm", GBM_PARAMS)
    gmm = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(X[tr], tl)
    gmm_kin = GenerativeGMM(GMM_COMPONENTS, reg_covar=GMM_REG_COVAR).fit(X[tr][:, kin_idx], tl)
    Xe = X[eval_idx]
    ll = {"filter-GBM": scaled_likelihood(predict_proba_3class(gbm, Xe), prior),
          "filter-GBM-kin": scaled_likelihood(predict_proba_3class(gbm_kin, Xe[:, kin_idx]), prior),
          "filter-GMM": gmm.likelihood(Xe),
          "filter-GMM-kin": gmm_kin.likelihood(Xe[:, kin_idx])}
    pos = ctx.pos_in_track[eval_idx]
    out = {}
    for m, l in ll.items():
        full = np.zeros((n, 3)); full[eval_idx] = l
        b = np.zeros((n, 3)); b[eval_idx] = windowed_beliefs(full, eval_idx, pos, w, A)
        out[m] = b
    return out


def binned_recall(B, mask_fn, bins):
    """Per-bin recall of the correct side over eval lane-change frames, per track first."""
    res = []
    for lo, hi in bins:
        per_track = []
        for k in lc:
            idx = ctx.g_idx[k]
            m = mask_fn(idx, lo, hi)
            if m.any():
                per_track.append(np.mean(B[idx[m]].argmax(1) == ctx.key_side[k]))
        res.append((100 * np.mean(per_track) if per_track else np.nan, len(per_track)))
    return res


def keep_specificity(B):
    return 100 * np.mean([np.mean(B[ctx.g_idx[k]].argmax(1) == 0) for k in kl])


def commit_vs_onset(B):
    """Track-level FA_TARGET operating point; sustained commitment start vs onset."""
    tau = float(np.quantile([B[ctx.g_idx[k]][:, 1:].max() for k in kl], 1 - FA_TARGET))
    before = 0
    for k, on in zip(lc, onset_leads):
        s = ctx.key_side[k]; idx = ctx.g_idx[k]
        pre = ttlc_s[idx] > 0
        fire = B[idx][pre, s] >= tau; t = ttlc_s[idx][pre]
        if not (len(fire) and fire[-1]):
            continue
        r = len(fire) - 1
        while r - 1 >= 0 and fire[r - 1]:
            r -= 1
        before += t[r] > on
    return dict(committed_before_onset=100 * before / len(lc))


rows_c, rows_o, rows_t = [], [], []
for H in TRAIN_HS:
    print(f"\n===== training horizon H={H}s (w={W_S}s) =====")
    Bs = model_beliefs(H)
    cbins = [(lo, lo + CROSS_BIN_S) for lo in np.arange(0, H, CROSS_BIN_S)]
    print("  T1 recall by time to crossing (s):  " + "  ".join(f"({a:g},{b:g}]" for a, b in cbins))
    for m in MODELS:
        B = Bs[m]
        rc = binned_recall(B, lambda idx, lo, hi: (ttlc_s[idx] > lo) & (ttlc_s[idx] <= hi), cbins)
        spec = keep_specificity(B)
        print(f"    {m:<15} " + "  ".join(f"{r:6.1f}" for r, _ in rc) + f"   | keep-lane spec {spec:.1f}")
        for (lo, hi), (r, nt) in zip(cbins, rc):
            rows_c.append(dict(H=H, model=m, lo=lo, hi=hi, recall=r, n_tracks=nt, keep_spec=spec))
        ro = binned_recall(B, lambda idx, lo, hi: (tto_all[idx] > lo) & (tto_all[idx] <= hi)
                           & (ttlc_s[idx] > 0) & (ttlc_s[idx] <= H), ONSET_BINS)
        for (lo, hi), (r, nt) in zip(ONSET_BINS, ro):
            rows_o.append(dict(H=H, model=m, lo=lo, hi=hi, recall=r, n_tracks=nt))
        ct = commit_vs_onset(B)
        rows_t.append(dict(H=H, model=m, **ct))
    print("  T2 recall by time BEFORE onset of lateral motion (s): "
          + "  ".join("after" if not np.isfinite(a) else f"({a:g},{b:g}]" for a, b in ONSET_BINS))
    for m in MODELS:
        r = [x for x in rows_o if x["H"] == H and x["model"] == m]
        print(f"    {m:<15} " + "  ".join(f"{x['recall']:6.1f}" for x in r)
              + "   (tracks: " + "/".join(str(x["n_tracks"]) for x in r) + ")")
    print(f"  T3 sustained commitment at {100 * FA_TARGET:.0f}% keep-lane FA vs onset:")
    for x in [x for x in rows_t if x["H"] == H]:
        print(f"    {x['model']:<15} committed-before-onset={x['committed_before_onset']:.1f}%")

pd.DataFrame(rows_c).to_csv(FIG / "paper_ttm_crossing.csv", index=False)
pd.DataFrame(rows_o).to_csv(FIG / "paper_ttm_onset.csv", index=False)
pd.DataFrame(rows_t).to_csv(FIG / "paper_ttm_commit.csv", index=False)

fig, ax = plt.subplots(1, len(TRAIN_HS), figsize=(5.5 * len(TRAIN_HS), 4.2), squeeze=False)
rc = pd.DataFrame(rows_c)
for a, H in zip(ax[0], TRAIN_HS):
    for m in MODELS:
        d = rc[(rc.H == H) & (rc.model == m)]
        a.plot((d.lo + d.hi) / 2, d.recall, "o-", label=m)
    a.set_xlabel("time to lane crossing (s)"); a.set_ylabel("lane-change recall %")
    a.set_title(f"trained on H={H}s"); a.invert_xaxis()
ax[0, 0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "paper_ttm.png", dpi=130); plt.close()
print("\nsaved figures/paper_ttm_{crossing,onset,commit}.csv and paper_ttm.png")
