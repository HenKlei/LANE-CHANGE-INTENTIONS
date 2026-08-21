"""Stage 1b of data preparation: raw highD tracks -> 8-neighbour surround table.

For every track frame, look up the vehicle in each of highD's eight native surround
slots (precedingId, followingId, and left/right {Preceding,Alongside,Following}Id) and
emit, per slot, the direction-normalised centre-to-centre longitudinal distance (dx),
the relative speed (dv), and a present flag. An absent slot -> dx=dv=NaN, present=0.

  Input   data/raw_data/<rec>/<rec>_tracks.csv   (licensed highD; obtain separately, see
                                                   build_features.py / the README)
  Output  data/processed_data/neighbor_features.csv
          columns: recordingId, trackId, frame, then <slot>_{dx,dv,present} for the 8 slots

build_model_table.py joins this against final_features.csv (stage 1) into model_table.csv.

Conventions:
  * position    = vehicle centre; highD x is the top-left bbox corner, so centre = x + width/2
  * dx, dv > 0  = neighbour ahead / faster, using sign(ego xVelocity) to normalise the two
                  highD driving directions (direction 1 travels in -x, direction 2 in +x)
  * present     = (slot id != 0); absent neighbours carry NaN gap/speed
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ============================== CONFIG (adjustable) ==============================
RAW_DATA = ROOT / "data" / "raw_data"
PROC = ROOT / "data" / "processed_data"
OUT = PROC / "neighbor_features.csv"
FINAL_FEATURES = PROC / "final_features.csv"                 # recordings to cover (stage 1 output)
CANDIDATE_RECORDINGS = [f"{i:02d}" for i in range(1, 21)]    # fallback if final_features is absent
# highD recordings 58-60 break surround extraction upstream; skip them programmatically so
# reproducers need not delete raw files. Inert at our 01-20 scope -- a guard if it ever widens.
EXCLUDE_RECORDINGS = {"58", "59", "60"}

# surround slot -> highD native surrounding-vehicle id column
SLOTS = {
    "ego_pre": "precedingId",         "ego_fol": "followingId",
    "left_pre": "leftPrecedingId",    "left_along": "leftAlongsideId",   "left_fol": "leftFollowingId",
    "right_pre": "rightPrecedingId",  "right_along": "rightAlongsideId", "right_fol": "rightFollowingId",
}
# ================================================================================

ID_COLS = list(SLOTS.values())
OUT_COLS = (["recordingId", "trackId", "frame"]
            + [f"{s}_{q}" for s in SLOTS for q in ("dx", "dv", "present")])


def surround_for_recording(rec):
    """8-neighbour surround features for every track frame of one highD recording."""
    tracks = pd.read_csv(RAW_DATA / rec / f"{rec}_tracks.csv",
                         usecols=["frame", "id", "x", "xVelocity", "width"] + ID_COLS)
    cx = tracks["x"].values + tracks["width"].values / 2.0      # vehicle centre (longitudinal)
    v = tracks["xVelocity"].values
    d = np.sign(v)                                              # +1 travels in +x, -1 in -x
    look = pd.DataFrame({"frame": tracks["frame"].values, "n_id": tracks["id"].values,
                         "cx": cx, "nv": v})                    # per-frame centre/speed by vehicle id
    order = np.arange(len(tracks))
    out = {"recordingId": int(rec), "trackId": tracks["id"].values, "frame": tracks["frame"].values}
    for slot, idc in SLOTS.items():
        key = pd.DataFrame({"frame": tracks["frame"].values, "n_id": tracks[idc].values, "_o": order})
        m = key.merge(look, on=["frame", "n_id"], how="left").sort_values("_o")
        absent = tracks[idc].values == 0
        dx = (m["cx"].values - cx) * d
        dv = (m["nv"].values - v) * d
        out[f"{slot}_dx"] = np.where(absent, np.nan, dx)
        out[f"{slot}_dv"] = np.where(absent, np.nan, dv)
        out[f"{slot}_present"] = (~absent).astype(int)
    return pd.DataFrame(out)[OUT_COLS]


def recordings_to_process():
    """Recordings covered by stage 1 (final_features), or the candidate range as a fallback."""
    if FINAL_FEATURES.exists():
        recs = pd.read_csv(FINAL_FEATURES, usecols=["recordingId"])["recordingId"].unique()
        return [f"{int(r):02d}" for r in sorted(recs)]
    return list(CANDIDATE_RECORDINGS)


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    recs = [r for r in recordings_to_process() if r not in EXCLUDE_RECORDINGS]
    print(f"processing {len(recs)} recording(s): {recs}")
    if OUT.exists():
        OUT.unlink()
    header, total = True, 0
    for rec in recs:
        try:
            df = surround_for_recording(rec)
        except FileNotFoundError:
            print(f"  skipping recording {rec}: raw files not found under {RAW_DATA}")
            continue
        except Exception as e:                       # noqa: BLE001 -- log-and-skip a bad recording
            print(f"  skipping recording {rec}: {type(e).__name__}: {e}")
            continue
        df.to_csv(OUT, mode="a", header=header, index=False)
        header = False; total += len(df)
        print(f"  {rec}: {len(df):,} rows  (total {total:,})")

    if total == 0:
        raise SystemExit(f"no recordings processed -- check {RAW_DATA} (see the README on obtaining highD).")
    print(f"\nsaved {OUT}  ({total:,} rows)")


if __name__ == "__main__":
    main()
