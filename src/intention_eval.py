"""Shared evaluation utilities for the intention-filter experiments.

Factored out of the experiment drivers so multiple scripts (the main
`fit_intention_filter.py` and the isolated `anticipation_lead_sweep.py`) can
reuse the exact same sampling / labelling / training / scoring logic without
importing one another. A single `DataCtx` bundles the per-frame arrays and the
track-level train/test split so the helpers stay stateless.
"""
from types import SimpleNamespace
import numpy as np
import pandas as pd

from src.preprocessing import impute_neighbors
from src.intention_filter import (fit_classifier, predict_proba_3class,
                                   belief_at, filter_track, scope_features)


# ---------------- dataset context ----------------
def build_context(model_table_csv, fps=25, train_frac=0.7, seed=42, dtype=None):
    """Load model_table, impute neighbours, index per-track, split by track.
    Returns a DataCtx with everything the helpers need.

    ``dtype`` is passed straight to ``pd.read_csv`` (e.g. a defaultdict mapping
    feature columns to float32) to cut peak memory on large tables; default None
    matches a plain float64 load exactly."""
    df = impute_neighbors(pd.read_csv(model_table_csv, dtype=dtype))
    df = df.sort_values(["recordingId", "trackId", "frame"]).reset_index(drop=True)
    side = df["side"].values
    ttlc_f = df["ttlc_s"].values * fps

    g_idx = {k: np.asarray(v) for k, v in
             df.groupby(["recordingId", "trackId"]).groups.items()}
    keys = list(g_idx.keys())
    key_side = {k: side[g_idx[k][0]] for k in keys}
    pos_in_track = np.empty(len(df), dtype=np.int64)
    row_track_idx = np.empty(len(df), dtype=np.int64)
    for ti, k in enumerate(keys):
        idx = g_idx[k]
        pos_in_track[idx] = np.arange(len(idx))
        row_track_idx[idx] = ti

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(keys))
    cut = int(train_frac * len(keys))
    train_keys = set(keys[i] for i in perm[:cut])
    test_keys = [keys[i] for i in perm[cut:]]
    is_train = df.set_index(["recordingId", "trackId"]).index.isin(list(train_keys))

    return SimpleNamespace(df=df, fps=fps, side=side, ttlc_f=ttlc_f, g_idx=g_idx,
                           keys=keys, key_side=key_side, pos_in_track=pos_in_track,
                           row_track_idx=row_track_idx, train_keys=train_keys,
                           test_keys=test_keys, is_train=is_train)


# ---------------- labelling ----------------
def label_band(ctx, min_lead_s, horizon_s):
    """Per-frame intention label: side iff min_lead_s < ttlc_s <= horizon_s."""
    inh = (ctx.ttlc_f > min_lead_s * ctx.fps) & (ctx.ttlc_f <= horizon_s * ctx.fps)
    return np.where((ctx.side != 0) & inh, ctx.side, 0).astype(int)


# ---------------- sampling (De Cristofaro balanced protocol) ----------------
def sample_instants(ctx, track_subset, y, seed):
    """One sample per manoeuvre at a random in-band lead time + balanced LK."""
    rng = np.random.RandomState(seed)
    lc = [k for k in track_subset if ctx.key_side[k] != 0]
    lk = [k for k in track_subset if ctx.key_side[k] == 0]
    rows, labs = [], []
    for k in lc:
        idx = ctx.g_idx[k]; cand = idx[y[idx] == ctx.key_side[k]]
        if len(cand):
            rows.append(cand[rng.randint(len(cand))]); labs.append(ctx.key_side[k])
    n = len(rows)
    for k in [lk[j] for j in rng.choice(len(lk), min(n, len(lk)), replace=False)]:
        rows.append(ctx.g_idx[k][rng.randint(len(ctx.g_idx[k]))]); labs.append(0)
    return np.array(rows), np.array(labs)


def sample_balanced_instants(ctx, track_subset, y, seed):
    """Like ``sample_instants`` but subsamples every class to the min count so the
    result has EXACTLY equal K=L=R. One frame per track (an in-band instant for a
    manoeuvre track, a random frame for a lane-keep track) → approx iid across
    vehicles. Returns (rows, labs)."""
    rng = np.random.RandomState(seed)
    pools = {0: [], 1: [], 2: []}
    for k in track_subset:
        s = int(ctx.key_side[k]); idx = ctx.g_idx[k]
        if s == 0:
            pools[0].append(int(idx[rng.randint(len(idx))]))
        else:
            cand = idx[y[idx] == s]
            if len(cand):
                pools[s].append(int(cand[rng.randint(len(cand))]))
    m = min(len(pools[0]), len(pools[1]), len(pools[2]))
    rows, labs = [], []
    for c in (0, 1, 2):
        pool = np.asarray(pools[c])
        for j in rng.choice(len(pool), m, replace=False):
            rows.append(pool[j]); labs.append(c)
    return np.array(rows, dtype=np.int64), np.array(labs, dtype=int)


# ---------------- metrics ----------------
def ece_pchange(pchange, ychange, nb=10):
    bins = np.linspace(0, 1, nb + 1); e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (pchange >= a) & (pchange < b)
        if m.sum():
            e += m.mean() * abs(pchange[m].mean() - ychange[m].mean())
    return e


def classwise_ece(proba, y, nb=10):
    """Mean one-vs-rest ECE over the 3 classes: for each class c, the ECE of its
    predicted probability proba[:,c] against the indicator 1[y==c] (same binning
    as ``ece_pchange``). Complements the binary P(change) ECE for a 3-class model."""
    y = np.asarray(y, int); proba = np.asarray(proba, float)
    return float(np.mean([ece_pchange(proba[:, c], (y == c).astype(int), nb)
                          for c in (0, 1, 2)]))


def per_class_report(y_true, y_pred, labels=(0, 1, 2)):
    """Confusion matrix + per-class precision/recall/F1 + macro-F1 (sklearn). Returns a
    dict {confusion (3x3), precision (3,), recall (3,), f1 (3,), macro_f1}."""
    from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score)
    lab = list(labels)
    return dict(
        confusion=confusion_matrix(y_true, y_pred, labels=lab),
        precision=precision_score(y_true, y_pred, labels=lab, average=None, zero_division=0),
        recall=recall_score(y_true, y_pred, labels=lab, average=None, zero_division=0),
        f1=f1_score(y_true, y_pred, labels=lab, average=None, zero_division=0),
        macro_f1=float(f1_score(y_true, y_pred, labels=lab, average="macro", zero_division=0)),
    )


# ---------------- classifier train + per-frame scoring ----------------
def train_and_score(ctx, scope, feats, y, classifier, params):
    """Train classifier(s) on balanced TRAIN instants; return per-frame proba
    (n,3) and the (balanced) training class prior."""
    df = ctx.df
    tr_rows, tr_lab = sample_instants(ctx, [k for k in ctx.keys if k in ctx.train_keys], y, 0)
    prior = np.array([(tr_lab == c).mean() for c in (0, 1, 2)])
    if scope == "target_lane":
        proba = np.zeros((len(df), 3))
        for d, s in [("left", 1), ("right", 2)]:
            m = fit_classifier(df.loc[tr_rows, feats[d]].values,
                               (tr_lab == s).astype(int), classifier, params)
            proba[:, s] = m.predict_proba(df[feats[d]].values)[:, list(m.classes_).index(1)]
        proba[:, 0] = np.clip(1 - proba[:, 1] - proba[:, 2], 1e-9, None)
        return proba / proba.sum(1, keepdims=True), prior
    m = fit_classifier(df.loc[tr_rows, feats].values, tr_lab, classifier, params)
    return predict_proba_3class(m, df[feats].values), prior


# ---------------- filtered beliefs at instants / imbalanced eval ----------------
def beliefs_at(ctx, rows, w, proba_all, ll_all, A, b0):
    if w <= 0:
        return proba_all[rows]
    out = np.zeros((len(rows), 3))
    for i, gi in enumerate(rows):
        k = ctx.keys[ctx.row_track_idx[gi]]
        out[i] = belief_at(ll_all[ctx.g_idx[k]], ctx.pos_in_track[gi], A, w, b0)
    return out


def imbalanced_eval(ctx, track_subset, y, proba_all, ll_all, A, w, b0):
    """Natural-distribution metrics over all frames of the given tracks."""
    from sklearn.metrics import (balanced_accuracy_score, f1_score,
                                  average_precision_score)
    ys, bs = [], []
    for k in track_subset:
        idx = ctx.g_idx[k]
        bs.append(proba_all[idx] if w <= 0 else filter_track(ll_all[idx], A, w, b0))
        ys.append(y[idx])
    yt = np.concatenate(ys); B = np.vstack(bs); pred = B.argmax(1)
    out = dict(bal_acc=100 * balanced_accuracy_score(yt, pred),
               macro_f1=100 * f1_score(yt, pred, average="macro"))
    for s, nm in [(1, "L"), (2, "R")]:
        out[f"prauc_{nm}"] = average_precision_score((yt == s).astype(int), B[:, s])
        tau = np.quantile(B[yt == 0, s], 0.95)
        out[f"rec_{nm}"] = float((B[(yt == s), s] > tau).mean())
    return out
