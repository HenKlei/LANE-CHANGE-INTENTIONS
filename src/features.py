"""Stage-1 ego-feature extraction: raw highD tracks -> per-frame ego table.

For each recording the raw tracks are loaded and labelled (see
``labeling.extract_frame_intentions``); the same-lane preceding-vehicle gap
(``delta_x``) and relative speed (``delta_v``) are then appended, together with
presence flags for the preceding/following vehicle. Recordings that fail to load or
parse are logged and skipped so a single bad file does not abort the batch.
"""
import pandas as pd
from tqdm import tqdm
from src.data_loader import load_tracks
from src.labeling import extract_frame_intentions


def generate_dynamic_dataset(recording_ids, raw_data_path):
    """Extract per-frame ego features for the given highD recordings.

    Returns a single concatenated DataFrame (empty if nothing could be extracted).
    """
    all_recordings = []

    for rec in tqdm(recording_ids, desc="Features Extraction"):
        try:
            tracks, meta = load_tracks(raw_data_path, rec)
            df_labeled = extract_frame_intentions(tracks, meta)
            if df_labeled.empty:
                continue
            df_labeled["recordingId"] = rec

            # same-lane preceding vehicle: join its x / xVelocity onto each ego frame
            df_reference = tracks[["frame", "id", "x", "xVelocity"]].copy()
            df_reference.columns = ["frame", "precedingId", "prec_x", "prec_vx"]
            df_merged = pd.merge(df_labeled, df_reference,
                                 on=["frame", "precedingId"], how="left")

            df_merged["delta_x"] = df_merged["prec_x"] - df_merged["x"]
            df_merged["delta_v"] = df_merged["prec_vx"] - df_merged["vx"]
            df_merged["has_preceding"] = (df_merged["precedingId"] != 0).astype(int)
            df_merged["has_following"] = (df_merged["followingId"] != 0).astype(int)
            df_merged["delta_x"] = df_merged["delta_x"].fillna(0)
            df_merged["delta_v"] = df_merged["delta_v"].fillna(0)

            all_recordings.append(df_merged.drop(columns=["prec_x", "prec_vx"]))

        except Exception as e:                       # log and skip a bad recording
            print(f"Error (Rec {rec}): {e}")
            continue

    if not all_recordings:
        return pd.DataFrame()

    return pd.concat(all_recordings, ignore_index=True)
