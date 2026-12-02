"""Revision: composition of the data (reviewer request: number of lane changes in highD,
left/right distribution, and the selection leading to the final evaluation samples).

Rows written to figures/paper_dataset.csv:
  all        all highD recordings found under data/raw_data (60 for the full dataset)
  selected   the recordings selected by scripts/build_features.py (same ranking function)
  filtered   tracks in the model table (single manoeuvre, >= 50 frames), driver-relative side
  train / calibration / evaluation
             the track-level split used by every paper script (calib_eval_split)
Columns: tracks, K (no lane change), L / R (exactly one lane change to the driver's
left / right), several (more than one lane change), events (sum of highD numLaneChanges),
frames (vehicle frames), hours and locations (raw rows only).

Additionally figures/paper_dataset_onset.csv: statistics of the onset of the lateral motion
(src.anticipation.lateral_onset) over all lane changes of the model table -- median and
10/90% quantiles of the time from the onset to the lane crossing, the share of lane-keeping
frames with |v_y| >= the threshold, and the median for alternative thresholds.

The left/right side of the raw rows uses the same rule as src.anticipation
(driver-left <=> (laneId_last - laneId_first) * sign(mean vx) < 0). Tracks with exactly one
lane change but identical first and last lane would be discarded by src.labeling and
counted as neither L nor R; their number is reported in the 'ambiguous' column (0 in highD).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from src.experiment import FPS, load_context, calib_eval_split
from src.anticipation import lateral_onset
import build_features as BF                      # recording selection of the pipeline

# ============================== CONFIG (adjustable) ==============================
RAW_DATA = BF.RAW_DATA
ALL_RECORDINGS = sorted(p.name for p in RAW_DATA.iterdir() if p.is_dir())
CALIB_EVAL_SEED = 7
ONSET_THR = 0.2                       # m/s, onset of the lateral motion (as in paper_ttm.py)
ONSET_THR_SENSITIVITY = [0.1, 0.3]    # alternative thresholds (median lead only)
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
# ================================================================================


def raw_counts(recordings):
    """Track counts by manoeuvre type over the raw highD files of `recordings`, plus the
    number of vehicle frames, the recorded duration (h) and the number of locations."""
    c = dict(tracks=0, K=0, L=0, R=0, several=0, events=0, ambiguous=0, short=0,
             frames=0, hours=0.0, locations=0)
    locs = set()
    for rec in recordings:
        rm = pd.read_csv(RAW_DATA / rec / f"{rec}_recordingMeta.csv")
        c["hours"] += float(rm.duration.iloc[0]) / 3600
        locs.add(int(rm.locationId.iloc[0]))
        t = pd.read_csv(RAW_DATA / rec / f"{rec}_tracks.csv",
                        usecols=["id", "frame", "laneId", "xVelocity"]).sort_values(["id", "frame"])
        m = pd.read_csv(RAW_DATA / rec / f"{rec}_tracksMeta.csv").set_index("id")
        g = t.groupby("id")
        dl = (g.laneId.last() - g.laneId.first()).values
        vs = np.sign(g.xVelocity.mean()).values
        n = m.numLaneChanges.reindex(g.laneId.first().index).values
        one = n == 1
        c["tracks"] += len(n); c["events"] += int(n.sum())
        c["K"] += int((n == 0).sum()); c["several"] += int((n > 1).sum())
        c["L"] += int((one & (dl * vs < 0)).sum()); c["R"] += int((one & (dl * vs > 0)).sum())
        c["ambiguous"] += int((one & (dl == 0)).sum())
        c["short"] += int((m.numFrames < 50).sum())
        c["frames"] += int(m.numFrames.sum())
    c["locations"] = len(locs)
    return c


print("counting raw highD tracks ...")
selected = BF.rank_recordings_by_lane_changes(BF.CANDIDATE_RECORDINGS, RAW_DATA) \
             .head(BF.TOP_N)["recording"].tolist()
rows = [dict(row="all", n_recordings=len(ALL_RECORDINGS), **raw_counts(ALL_RECORDINGS)),
        dict(row="selected", n_recordings=len(selected), **raw_counts(selected))]
print(f"  selected recordings: {sorted(selected)}")

print("building context (model table) ...")
ctx = load_context(fps=FPS)
calib, evals = calib_eval_split(ctx, CALIB_EVAL_SEED)
train = [k for k in ctx.keys if k in ctx.train_keys]


def split_counts(name, keys):
    s = np.array([ctx.key_side[k] for k in keys])
    frames = int(sum(len(ctx.g_idx[k]) for k in keys))
    return dict(row=name, n_recordings=len({k[0] for k in keys}), tracks=len(keys),
                K=int((s == 0).sum()), L=int((s == 1).sum()), R=int((s == 2).sum()), several=0,
                events=int((s != 0).sum()), ambiguous=0, short=0, frames=frames,
                hours=np.nan, locations=np.nan)


rows += [split_counts("filtered", ctx.keys), split_counts("train", train),
         split_counts("calibration", calib), split_counts("evaluation", evals)]
res = pd.DataFrame(rows)
print(res.to_string(index=False))
sel = res.set_index("row")
print(f"\n  selected -> filtered: removed {sel.loc['selected', 'tracks'] - sel.loc['filtered', 'tracks']} tracks "
      f"({sel.loc['selected', 'several']} with several lane changes, "
      f"{sel.loc['selected', 'short']} shorter than 50 frames, "
      f"{sel.loc['selected', 'ambiguous']} ambiguous single changes)")
res.to_csv(FIG / "paper_dataset.csv", index=False)

# ---- onset of the lateral motion (Sec. "Definition of the lane-change event") ----
# over ALL lane-change tracks of the model table, as reported in the paper
tto, lead = lateral_onset(ctx.df, FPS, ONSET_THR)
first = np.array([ctx.g_idx[k][0] for k in ctx.keys if ctx.key_side[k] != 0])
leads = lead[first]
lk = ctx.side == 0
onset = dict(threshold_mps=ONSET_THR, n_lane_changes=len(leads),
             median_lead_s=float(np.median(leads)), q10_lead_s=float(np.quantile(leads, 0.1)),
             q90_lead_s=float(np.quantile(leads, 0.9)),
             lk_frames_above_threshold_pct=100 * float(np.mean(np.abs(ctx.df["vy"].values[lk]) >= ONSET_THR)))
for thr in ONSET_THR_SENSITIVITY:
    onset[f"median_lead_s_thr{thr:g}"] = float(np.median(lateral_onset(ctx.df, FPS, thr)[1][first]))
pd.DataFrame([onset]).to_csv(FIG / "paper_dataset_onset.csv", index=False)
print("\nonset of the lateral motion (all lane changes):")
for k_, v_ in onset.items():
    print(f"  {k_}: {v_:.3f}" if isinstance(v_, float) else f"  {k_}: {v_}")
print("saved figures/paper_dataset.csv and figures/paper_dataset_onset.csv")
