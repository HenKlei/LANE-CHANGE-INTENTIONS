"""Raw highD track loading for stage 1 of the data-preparation pipeline.

Reads a recording's ``<rec>_tracks.csv`` / ``<rec>_tracksMeta.csv`` and checks that
the columns the feature extraction relies on are present.
"""
from pathlib import Path
import pandas as pd

REQ_TRACKS_COLS = [
    "frame",
    "id",
    "laneId",
    "x",
    "y",
    "xAcceleration",
    "yAcceleration",
    "xVelocity",
    "yVelocity",
    "precedingId",
    "followingId",
]

REQ_META_COLS = [
    "id",
    "initialFrame",
    "finalFrame",
    "numFrames",
    "drivingDirection",
    "numLaneChanges",
]


def load_tracks(raw_data, rec_name):
    """Load the tracks and tracksMeta tables for one highD recording.

    Returns ``(tracks, meta)`` as DataFrames. Raises ``FileNotFoundError`` (with the
    offending path) if a file is missing, and ``ValueError`` if a required column is
    absent.
    """
    rec_dir = Path(raw_data) / rec_name
    tracks_path = rec_dir / f"{rec_name}_tracks.csv"
    meta_path = rec_dir / f"{rec_name}_tracksMeta.csv"

    tracks = pd.read_csv(tracks_path)
    meta = pd.read_csv(meta_path)

    missing_tracks = [c for c in REQ_TRACKS_COLS if c not in tracks.columns]
    if missing_tracks:
        raise ValueError(f"Missing TRACKS columns in {tracks_path}: {missing_tracks}")

    missing_meta = [c for c in REQ_META_COLS if c not in meta.columns]
    if missing_meta:
        raise ValueError(f"Missing META columns in {meta_path}: {missing_meta}")

    return tracks, meta
