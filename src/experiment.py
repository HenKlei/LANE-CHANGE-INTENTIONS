"""Shared experiment harness for the paper result scripts.

Removes the boilerplate that every driver repeated: the GBM hyper-parameters, the
memory-frugal context load, the calibration/evaluation track split, the transition
matrix, the occlusion wiring, and the emission/stacking helpers. Each paper_*
script is then just its CONFIG + sweep + plot.
"""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np

from src.intention_eval import build_context
from src.intention_filter import fit_classifier
from src.anticipation import estimate_transition_matrix
from src.occlusion import col_slot, sentinel_vec, droppable_slots, column_drop

ROOT = Path(__file__).resolve().parents[1]
FPS = 25
MODEL_TABLE = ROOT / "data" / "processed_data" / "model_table.csv"

# shared GBM hyper-parameters (regularised HistGradientBoosting)
GBM_PARAMS = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                  l2_regularization=1.0, min_samples_leaf=50,
                  early_stopping=True, validation_fraction=0.15, random_state=0)

# ids as small ints, features float32 -> ~halves peak memory on the 6.3M-row table
_ID_DTYPES = {"recordingId": "int32", "trackId": "int32", "frame": "int32",
              "laneId": "int16", "side": "int8", "y_intent": "int8"}


class Timer:
    """Context manager measuring wall-clock seconds: `with Timer() as t: ...; t.dt`."""
    def __enter__(self):
        self._t0 = perf_counter(); return self

    def __exit__(self, *exc):
        self.dt = perf_counter() - self._t0


def load_context(fps=FPS, csv=MODEL_TABLE):
    """build_context with the compact-dtype (float32/int) load."""
    return build_context(csv, fps=fps, dtype=defaultdict(lambda: "float32", _ID_DTYPES))


def calib_eval_split(ctx, seed=7):
    """Split the held-out test tracks 50/50 into (calibration, evaluation) track
    lists -- shared by all paper scripts so the eval set is identical everywhere."""
    rng = np.random.RandomState(seed)
    tk = list(ctx.test_keys); rng.shuffle(tk)
    h = len(tk) // 2
    return tk[:h], tk[h:]


def transition_matrix(ctx, y, alpha=1.0):
    """Laplace-smoothed intention transition matrix A from the TRAIN label sequence."""
    dfy = ctx.df[["recordingId", "trackId", "frame"]].copy(); dfy["y"] = y
    A, _ = estimate_transition_matrix(dfy[ctx.is_train], "y", alpha=alpha)
    return A


def scatter(vals, idx, n, k=3):
    """Place per-eval-frame rows `vals` (m,k) into a full (n,k) array at `idx`."""
    out = np.zeros((n, k)); out[idx] = vals
    return out


def occlusion_setup(ctx, feats, keys):
    """Precompute everything the occlusion experiments need over the frames of
    `keys`: column->slot map, kinematic columns, droppable slots, sentinel vector,
    the clean feature matrix X, per-feature training mean, and per-track ids (LOCF)."""
    col_slots = [col_slot(c) for c in feats]
    idx = np.concatenate([ctx.g_idx[k] for k in keys])
    return SimpleNamespace(
        col_slots=col_slots,
        kin_idx=[i for i, s in enumerate(col_slots) if s is None],
        droppable=droppable_slots(feats),
        slot_pos={s: j for j, s in enumerate(droppable_slots(feats))},
        absent_vec=sentinel_vec(feats),
        idx=idx,
        X=ctx.df[feats].values[idx].copy(),
        feat_mean=ctx.df.loc[ctx.is_train, feats].mean().values.astype(float),
        tid=np.concatenate([np.full(len(ctx.g_idx[k]), i) for i, k in enumerate(keys)]),
    )


def train_gbm(ctx, feats, tr, tl, augment=False, fill=None, occ=None,
              n_aug=3, max_rate=0.8, seed=0):
    """Fit a GBM on the training instants (tr, tl). With ``augment=True`` add
    ``n_aug`` dropout-augmented copies: each copy drops slots per-instant at a random
    rate ~U[0, max_rate] (a mixture of severities) and imputes the dropped columns
    with ``fill`` (an absent-sentinel or the feature mean). ``occ`` supplies the
    slot maps (from ``occlusion_setup``). The generative GMM is never augmented --
    this is for the discriminative baselines only."""
    Xtr = ctx.df.loc[tr, feats].values
    if not augment:
        return fit_classifier(Xtr, tl, "gbm", GBM_PARAMS)
    rng = np.random.RandomState(seed); ns = len(occ.droppable)
    Xs, ys = [Xtr], [tl]
    for _ in range(n_aug):
        smask = rng.random((len(Xtr), ns)) < rng.uniform(0, max_rate, size=(len(Xtr), 1))
        dcol = column_drop(smask, occ.col_slots, occ.slot_pos)
        Xs.append(np.where(dcol, fill, Xtr)); ys.append(tl)
    return fit_classifier(np.vstack(Xs), np.concatenate(ys), "gbm", GBM_PARAMS)


def stack_windows(ctx, rows, Xsrc, sw):
    """Concatenate the sw frames ending at each instant (edge-padded at track start)
    -> (len(rows), D*sw). Xsrc is the (n, D) per-frame feature source."""
    D = Xsrc.shape[1]
    out = np.empty((len(rows), D * sw), dtype=Xsrc.dtype)
    for i, gi in enumerate(rows):
        idx = ctx.g_idx[ctx.keys[ctx.row_track_idx[gi]]]; p = ctx.pos_in_track[gi]
        pos = np.clip(np.arange(p - sw + 1, p + 1), 0, None)
        out[i] = Xsrc[idx[pos]].ravel()
    return out
