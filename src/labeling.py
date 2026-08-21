"""Stage-1 track labelling: assign a preliminary manoeuvre label per track.

``get_intention_label`` classifies a track from its start/end lane and lane-change
count; ``extract_frame_intentions`` applies it to every vehicle in a recording and
returns the per-frame ego rows for the retained (single-manoeuvre) tracks.

The left/right value here is the raw image-frame ``laneId`` comparison and is only a
coarse, preliminary label whose main purpose is to retain single-manoeuvre tracks.
The driver-relative side used for modelling is derived later in
``anticipation.add_anticipation_labels``.
"""
import pandas as pd


def get_intention_label(start_lane, end_lane, num_changes):
    """Preliminary track label: 0 = keep, 1/2 = single change (image-frame
    left/right by ``laneId``), -1 = discard (multi-change or ambiguous)."""
    if num_changes == 0:
        return 0

    if num_changes > 1:
        return -1

    if end_lane < start_lane:
        return 1
    elif end_lane > start_lane:
        return 2

    return -1


def extract_frame_intentions(df_tracks: pd.DataFrame, df_meta: pd.DataFrame) -> pd.DataFrame:
    """Per-frame ego rows for the retained tracks of one recording.

    Tracks shorter than 50 frames or with a discard label (-1) are skipped. Kinematic
    columns are renamed (vx/vy/ax/ay, trackId) and the track label is attached.
    Returns an empty DataFrame if no track is retained.
    """
    labeled_frames = []

    for _, meta_row in df_meta.iterrows():
        vehicle_id = meta_row["id"]
        num_lane_changes = meta_row["numLaneChanges"]

        vehicle_tracks = df_tracks[df_tracks["id"] == vehicle_id].sort_values("frame")
        if len(vehicle_tracks) < 50:
            continue

        start_lane = vehicle_tracks.iloc[0]["laneId"]
        end_lane = vehicle_tracks.iloc[-1]["laneId"]

        label_id = get_intention_label(start_lane, end_lane, num_lane_changes)
        if label_id == -1:
            continue

        frame_data = vehicle_tracks[[
            "frame", "id", "laneId", "x", "y", "xVelocity", "yVelocity",
            "xAcceleration", "yAcceleration", "precedingId", "followingId",
        ]].copy()
        frame_data["label"] = label_id
        labeled_frames.append(frame_data)

    if not labeled_frames:
        return pd.DataFrame()

    final_df = pd.concat(labeled_frames, ignore_index=True)
    return final_df.rename(columns={
        "id": "trackId",
        "xVelocity": "vx", "yVelocity": "vy",
        "xAcceleration": "ax", "yAcceleration": "ay",
    })
