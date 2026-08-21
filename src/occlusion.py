"""Occlusion / missing-observation utilities shared by the robustness experiments.

Per-slot neighbour dropout (independent or correlated bursts) plus the standard
imputations (sentinel / mean / LOCF), factored out of the drivers so
``scripts/paper_robustness.py`` and ``scripts/paper_burstlength.py`` reuse identical
logic. All functions are pure (no hidden state); callers cache masks if they wish.

Conventions follow ``src.preprocessing``: a neighbour column is ``{slot}_{dx|dv|present}``
with ``slot in NEIGHBOR_SLOTS``; an absent neighbour has ``dx = ±FAR_GAP`` (sign by
whether the slot is behind), ``dv = 0``, ``present = 0``. Kinematic columns (no slot)
are never dropped.
"""
import numpy as np
import pandas as pd

from src.preprocessing import NEIGHBOR_SLOTS, NEIGHBOR_BEHIND, FAR_GAP


def col_slot(col):
    """Neighbour slot a feature column belongs to, or None for kinematics."""
    for suf in ("_dx", "_dv", "_present"):
        if col.endswith(suf) and col[: -len(suf)] in NEIGHBOR_SLOTS:
            return col[: -len(suf)]
    return None


def absent_value(col):
    """Sentinel value for an absent neighbour column (per preprocessing conventions)."""
    if col.endswith("_dx"):
        return -FAR_GAP if col[:-3] in NEIGHBOR_BEHIND else FAR_GAP
    return 0.0                                    # _dv / _present


def sentinel_vec(feats):
    """(d,) array of absent-neighbour sentinels for the given feature columns."""
    return np.array([absent_value(c) if col_slot(c) else 0.0 for c in feats])


def droppable_slots(feats):
    """Neighbour slots that actually appear in ``feats`` (drop order = NEIGHBOR_SLOTS)."""
    present = {col_slot(c) for c in feats if col_slot(c)}
    return [s for s in NEIGHBOR_SLOTS if s in present]


def slot_dropout(g_idx, keys, n_slots, rho, dtype, seed, burst_len):
    """(N, n_slots) boolean drop mask over the frames of ``keys`` (concatenated in
    ``keys`` order, N = total frames). Kinematics are handled by the caller (never
    dropped).

    ``dtype='iid'``: each (frame, slot) dropped ~ Bernoulli(rho).
    ``dtype='bursty'``: per-slot 2-state Markov chain with mean burst ``burst_len``
    frames and marginal rate ``rho`` (p_stay = 1 - 1/burst_len,
    p_enter = rho (1 - p_stay) / (1 - rho))."""
    N = sum(len(g_idx[k]) for k in keys)
    if rho <= 0:
        return np.zeros((N, n_slots), bool)
    rng = np.random.RandomState(seed)
    if dtype == "iid":
        return rng.random((N, n_slots)) < rho
    p_stay = 1 - 1.0 / burst_len
    p_enter = rho * (1 - p_stay) / (1 - rho)
    blocks = []
    for k in keys:
        L = len(g_idx[k]); b = np.zeros((L, n_slots), bool); s = np.zeros(n_slots, bool)
        for i in range(L):
            r = rng.random(n_slots)
            s = np.where(s, r < p_stay, r < p_enter)   # all slots advance together
            b[i] = s
        blocks.append(b)
    return np.concatenate(blocks, axis=0)


def column_drop(slot_mask, col_slots, slot_pos):
    """Map an (N, n_slots) slot mask to an (N, d) feature-column drop mask."""
    dcol = np.zeros((slot_mask.shape[0], len(col_slots)), bool)
    for ci, s in enumerate(col_slots):
        if s is not None:
            dcol[:, ci] = slot_mask[:, slot_pos[s]]
    return dcol


def locf_impute(X, dcol, tid, feat_mean):
    """Last-observation-carried-forward per track. Rows are grouped by ``tid`` and
    assumed in frame order; a dropped entry reuses the last non-dropped value of that
    column within its track, and leading gaps (dropped before any observation) fall
    back to ``feat_mean``."""
    Xm = np.where(dcol, np.nan, X)
    Xf = pd.DataFrame(Xm).groupby(tid).ffill().values
    nan = np.where(np.isnan(Xf))
    Xf[nan] = np.take(feat_mean, nan[1])
    return Xf
