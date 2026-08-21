"""Shared feature preparation for training and inference.

The interaction features ``delta_x`` (gap to preceding vehicle) and ``delta_v``
(relative speed) are only meaningful when a preceding vehicle exists. For
vehicles with no preceding vehicle (``has_preceding == 0``) we impute a large
gap and zero relative speed.

This imputation MUST be applied identically at training and inference time.
Keeping it in one place avoids the train/serve skew that arises when the
training pipeline imputes these values but the inference pipeline scores the
raw (un-imputed) features the model never saw during fitting.
"""
import numpy as np
import pandas as pd

# A "no preceding vehicle" gap, in metres: large enough to read as "open road".
NO_PRECEDING_DELTA_X = 200.0
NO_PRECEDING_DELTA_V = 0.0


def impute_no_preceding(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with delta_x/delta_v imputed for no-preceding rows."""
    df = df.copy()
    mask = df["has_preceding"] == 0
    df.loc[mask, "delta_x"] = NO_PRECEDING_DELTA_X
    df.loc[mask, "delta_v"] = NO_PRECEDING_DELTA_V
    return df


def prepare_features(df: pd.DataFrame, feature_cols):
    """Apply the no-preceding imputation and return the feature matrix.

    Use this for BOTH GMM training and dynamic-inference scoring so the two
    paths cannot diverge.
    """
    return impute_no_preceding(df)[feature_cols].values


# --- 8-neighbour surround features ---------------------------------------
# Driver-relative slots; longitudinal gap dx is +ahead / -behind in the travel
# frame. An absent slot is imputed to a large gap with the slot's canonical sign
# and zero relative speed; the *_present flag lets a model tell "far" from
# "absent". Apply identically at train and inference time (same skew lesson).
NEIGHBOR_AHEAD = ["ego_pre", "left_pre", "right_pre"]
NEIGHBOR_BEHIND = ["ego_fol", "left_fol", "right_fol"]
NEIGHBOR_ALONGSIDE = ["left_along", "right_along"]
NEIGHBOR_SLOTS = NEIGHBOR_AHEAD + NEIGHBOR_BEHIND + NEIGHBOR_ALONGSIDE
FAR_GAP = 250.0  # metres; larger than any real observed gap (~200 m sight range)


def impute_neighbors(df: pd.DataFrame) -> pd.DataFrame:
    """Fill absent-neighbour dx/dv (NaN) with sentinels. Returns a copy."""
    df = df.copy()
    for slot in NEIGHBOR_SLOTS:
        far = FAR_GAP if slot not in NEIGHBOR_BEHIND else -FAR_GAP
        df[f"{slot}_dx"] = df[f"{slot}_dx"].fillna(far)
        df[f"{slot}_dv"] = df[f"{slot}_dv"].fillna(0.0)
    return df


# --- driver-relative lane-position / feasibility features ----------------
# Raw laneId is a poor encoding (global index, meaning flips with driving
# direction). These encode, from the driver's own frame: can a lane change to
# each side even happen, and where the lane sits between the edges. Optional
# feature GROUP -- omit LANE_FEATURES to reproduce the paper's lane-free setup.
LANE_FEATURES = ["can_go_left", "can_go_right", "lane_from_left", "n_lanes"]


def add_lane_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add driver-relative lane-structure features. Returns a copy.

    Requires recordingId, trackId, vx, laneId. Driving direction is taken from
    sign(mean vx) per track; the drivable lane set is the laneIds occupied in
    that recording+direction. highD geometry (laneId grows downward): upper road
    (vx<0) -> driver-left = higher laneId; lower road (vx>0) -> left = lower id.
    """
    df = df.reset_index(drop=True)
    dir_sign = np.sign(df.groupby(["recordingId", "trackId"], sort=False)["vx"]
                       .transform("mean")).values
    n = len(df)
    cgl = np.zeros(n, int); cgr = np.zeros(n, int)
    lfl = np.zeros(n, int); nlanes = np.zeros(n, int)
    tmp = df[["recordingId", "laneId"]].copy()
    tmp["_dir"] = dir_sign
    for (_, d), pos in tmp.groupby(["recordingId", "_dir"], sort=False).groups.items():
        pos = np.asarray(pos)
        lanes = np.sort(tmp.loc[pos, "laneId"].unique())
        L = tmp.loc[pos, "laneId"].values
        rank_asc = np.searchsorted(lanes, L)            # #lanes with smaller id
        if d > 0:                                        # lower road: left = lower id
            cgl[pos] = (L > lanes.min()).astype(int)
            cgr[pos] = (L < lanes.max()).astype(int)
            lfl[pos] = rank_asc
        else:                                            # upper road: left = higher id
            cgl[pos] = (L < lanes.max()).astype(int)
            cgr[pos] = (L > lanes.min()).astype(int)
            lfl[pos] = (len(lanes) - 1) - rank_asc
        nlanes[pos] = len(lanes)
    df["can_go_left"] = cgl
    df["can_go_right"] = cgr
    df["lane_from_left"] = lfl
    df["n_lanes"] = nlanes
    return df
