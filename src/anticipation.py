"""Driver-relative lane-change *anticipation* labels and data-estimated
transition matrices.

Two modelling choices are made here:
  * labels are computed in the DRIVER-RELATIVE frame (left/right as seen by the
    driver), consistent with highD's neighbour columns -- not the image-frame
    laneId arithmetic, which flips meaning between the two driving directions;
  * the transition matrix is ESTIMATED from the label sequences rather than
    hand-set.

State codes:  0 = LK (keep),  1 = LEFT change,  2 = RIGHT change.
"""
import numpy as np
import pandas as pd

LK, LEFT, RIGHT = 0, 1, 2
STATE_NAMES = {LK: "LK", LEFT: "LEFT", RIGHT: "RIGHT"}


def add_anticipation_labels(df, horizon_s=3.0, min_lead_s=0.0, fps=25):
    """Add driver-relative anticipation labels to a per-frame dataframe.

    Requires columns: recordingId, trackId, frame, laneId, vx.
    Adds:
        side     per-track maneuver side (0 LK / 1 LEFT / 2 RIGHT), driver-relative
        ttlc_s   time-to-lane-change in seconds (NaN if the track never changes)
        y_intent side if the change lies in the prediction band, else LK

    Prediction band (in time-to-lane-change):
        y_intent = side  iff  min_lead_s < ttlc_s <= horizon_s.
    `horizon_s` is the FAR edge (max lead / effective horizon); `min_lead_s` is
    the NEAR edge (a dead-zone that excludes frames within `min_lead_s` s of the
    crossing, forcing >= min_lead_s of genuine lead -> anticipation rather than
    last-moment detection). `min_lead_s=0` gives the plain cumulative
    within-`horizon_s` label. The event anchor is the lane-switch frame (first
    frame whose laneId leaves the starting lane).
    """
    df = df.sort_values(["recordingId", "trackId", "frame"]).reset_index(drop=True)
    g = df.groupby(["recordingId", "trackId"], sort=False)
    key = [df["recordingId"], df["trackId"]]

    start_lane = g["laneId"].transform("first")
    delta_lane = g["laneId"].transform("last") - start_lane
    vx_sign = np.sign(g["vx"].transform("mean"))

    # driver-LEFT  <=>  delta_lane * sign(vx) < 0   (from highD geometry:
    # laneId grows downward; upper road travels -x, lower road +x)
    side = np.where(delta_lane == 0, LK,
                    np.where(delta_lane * vx_sign < 0, LEFT, RIGHT))
    df["side"] = side.astype(int)

    changed = df["laneId"].ne(start_lane)
    switch_frame = (df["frame"].where(changed)
                      .groupby(key, sort=False).transform("min"))
    ttlc_frames = switch_frame - df["frame"]
    df["ttlc_s"] = np.where(df["side"].values != LK, ttlc_frames / fps, np.nan)

    in_horizon = (ttlc_frames > min_lead_s * fps) & (ttlc_frames <= horizon_s * fps)
    df["y_intent"] = np.where((df["side"].values != LK) & in_horizon,
                              df["side"].values, LK).astype(int)
    return df


def lateral_onset(df, fps=25, thr_mps=0.2):
    """Onset of the lateral motion of each lane change (reviewer request: the lane
    crossing is not the start of the manoeuvre).

    For a lane-change track let u_t = vy_t * sign(laneId_last - laneId_first) be the
    lateral velocity TOWARDS the target lane (highD: y and laneId both grow
    downward, so moving to a larger laneId means vy > 0). The onset is the first
    frame of the final contiguous run, ending at the last pre-crossing frame, in
    which u_t >= thr_mps. If the last pre-crossing frame is already below the
    threshold, the onset is placed at the crossing (lead 0).

    ``df`` must be sorted by (recordingId, trackId, frame) and carry laneId, vy,
    side, ttlc_s. Returns ``(tto_s, onset_lead_s)``: per-row time to onset in
    seconds (positive = before onset, NaN for lane-keep tracks) and a per-row copy
    of the track's onset lead (time from onset to crossing, NaN for lane-keep).
    """
    key = [df["recordingId"], df["trackId"]]
    g = df.groupby(key, sort=False)
    dlane = np.sign(g["laneId"].transform("last") - g["laneId"].transform("first")).values
    u = df["vy"].values * dlane
    ttlc_f = np.rint(df["ttlc_s"].values * fps)
    tto = np.full(len(df), np.nan); lead = np.full(len(df), np.nan)
    lc = df["side"].values != LK
    starts = np.flatnonzero(np.r_[True, (df["recordingId"].values[1:] != df["recordingId"].values[:-1])
                                  | (df["trackId"].values[1:] != df["trackId"].values[:-1])])
    ends = np.r_[starts[1:], len(df)]
    for a, b in zip(starts, ends):
        if not lc[a]:
            continue
        tf = ttlc_f[a:b]; pre = np.flatnonzero(tf > 0)
        if len(pre) == 0:
            continue
        on = pre[-1] + 1                                   # crossing frame (ttlc = 0)
        r = pre[-1]
        while r >= pre[0] and u[a + r] >= thr_mps:
            on = r; r -= 1
        on_ttlc = tf[on] if on < len(tf) else 0.0
        lead[a:b] = on_ttlc / fps
        tto[a:b] = (tf - on_ttlc) / fps
    return tto, lead


def estimate_transition_matrix(df, state_col="y_intent", alpha=0.0, states=(LK, LEFT, RIGHT)):
    """Maximum-likelihood (optionally Laplace-smoothed) transition matrix from
    per-frame state sequences. Transitions are counted WITHIN tracks only.

    Returns (A, counts): A is the row-normalised transition matrix, counts the
    raw transition counts, both indexed by `states` order.
    """
    df = df.sort_values(["recordingId", "trackId", "frame"])
    nxt = df.groupby(["recordingId", "trackId"], sort=False)[state_col].shift(-1)
    cur = df[state_col]
    mask = nxt.notna()
    counts = pd.crosstab(cur[mask], nxt[mask]).reindex(index=states, columns=states,
                                                       fill_value=0).values.astype(float)
    A = counts + alpha
    A = A / A.sum(axis=1, keepdims=True)
    return A, counts.astype(int)
