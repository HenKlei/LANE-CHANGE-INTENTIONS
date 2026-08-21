"""Stage 1 of data preparation: raw highD tracks -> labelled ego-feature table.

For each selected highD recording it loads the
raw ``*_tracks.csv`` / ``*_tracksMeta.csv``, assigns a per-track manoeuvre label, and
emits per-frame ego kinematics plus the same-lane preceding-vehicle gap.

  Input   (RAW_DATA / <rec> / <rec>_tracks.csv, _tracksMeta.csv)   -- obtained separately (see note)
  Output  (data/processed_data/final_features.csv)
          columns: recordingId, trackId, frame, laneId, x, y, vx, vy, ax, ay,
                   precedingId, followingId, label, delta_x, delta_v,
                   has_preceding, has_following

Recording selection reproduces the paper's set: among recordings 01-20, the TOP_N
with the most lane changes (ranked by tracksMeta ``numLaneChanges``).

NOTE. highD is NOT redistributed with this repository and is NOT downloaded by these
scripts. It is a licensed dataset from RWTH Aachen / levelXdata; obtain it there,
accept the usage agreement, and place the raw recordings under RAW_DATA locally.

NOTE. This produces final_features.csv only. The 8-neighbour surround table
(neighbor_features.csv) that build_model_table.py joins against is produced by a
separate surround-extraction step that is NOT part of this repository (see README).
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import load_tracks
from src.features import generate_dynamic_dataset

# ============================== CONFIG (adjustable) ==============================
RAW_DATA = ROOT / "data" / "raw_data"                      # licensed highD, placed locally
PROC = ROOT / "data" / "processed_data"
OUT = PROC / "final_features.csv"
CANDIDATE_RECORDINGS = [f"{i:02d}" for i in range(1, 21)]  # highD 01..20
TOP_N = 10                                                 # keep the N with most lane changes
# ================================================================================


def rank_recordings_by_lane_changes(recordings, raw_data):
    """(recording, numVehicles, laneChanges) sorted by lane changes, descending.
    Recordings whose raw files are missing are skipped with a warning."""
    rows = []
    for rec in recordings:
        try:
            _, meta = load_tracks(raw_data, rec)
        except FileNotFoundError:
            print(f"  skipping recording {rec}: raw files not found under {raw_data}")
            continue
        lane_changes = int((meta["numLaneChanges"] > 0).sum())
        rows.append({"recording": rec, "numVehicles": len(meta),
                     "laneChanges": lane_changes})
    return pd.DataFrame(rows).sort_values("laneChanges", ascending=False)


def main():
    PROC.mkdir(parents=True, exist_ok=True)

    print(f"ranking recordings by lane changes ({RAW_DATA}) ...")
    summary = rank_recordings_by_lane_changes(CANDIDATE_RECORDINGS, RAW_DATA)
    if summary.empty:
        raise SystemExit(f"no highD recordings found under {RAW_DATA} -- see the NOTE "
                         "in this script's docstring on obtaining the dataset.")
    selected = summary.head(TOP_N)["recording"].tolist()
    print(f"  selected top {len(selected)} of {len(summary)}: {selected}")

    print("extracting labelled ego features ...")
    final_df = generate_dynamic_dataset(selected, str(RAW_DATA))
    if final_df.empty:
        raise SystemExit("feature extraction produced no rows.")

    dist = final_df.drop_duplicates(["recordingId", "trackId"])["label"].value_counts().to_dict()
    print(f"  {len(final_df):,} frames, {final_df[['recordingId','trackId']].drop_duplicates().shape[0]:,} "
          f"tracks; per-track label dist (0=keep,1=left,2=right): {dist}")

    final_df.to_csv(OUT, index=False)
    print(f"\nsaved {OUT}  ({len(final_df):,} rows)")


if __name__ == "__main__":
    main()
