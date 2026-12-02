"""Recursive Bayesian intention filter.

Per-frame discriminative classifier -> scaled-likelihood -> bounded-window
recursive Bayes filter over the intention state {LK, L, R}. The classifier sees
only the current frame; history enters solely through the filter, whose memory
is the observation window ``w`` (in frames).

  scaled likelihood:  l_t(s) = P_hat(s | obs_t) / P_train(s)   (proportional to p(obs_t|s))
  filter recursion:   b_r = normalize( l_r * (b_{r-1} A) ),  b starts uniform
  prediction:         argmax_s b_t ;  b_t is the calibrated intention posterior

Feature scopes (built from src.preprocessing.NEIGHBOR_SLOTS):
  full        : kinematics + all 8 neighbour slots x {dx,dv,present}
  compact     : kinematics + same-lane lead & both target-lane lead/lag gaps
  target_lane : per-direction feature sets (left uses same+left, right uses same+right)
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

from src.preprocessing import NEIGHBOR_SLOTS

KIN = ["vx", "vy", "ax", "ay"]
STATES = (0, 1, 2)  # LK, LEFT, RIGHT
_EPS = 1e-12


# ---------------- feature scopes ----------------
def _sur(slots, quals=("dx", "dv", "present")):
    return [f"{s}_{q}" for s in slots for q in quals]


def scope_features(scope):
    """Return the feature columns for a scope.

    full/compact -> a single list (one 3-class classifier).
    target_lane  -> dict {'left': [...], 'right': [...]} (two per-direction binaries).
    """
    if scope == "full":
        return KIN + _sur(NEIGHBOR_SLOTS)
    if scope == "compact":
        # 16 (default): leader + follower gap & relative speed for the ego lane and
        # both adjacent lanes -- symmetric (alongside slots excluded: near-zero value)
        slots = ["ego_pre", "ego_fol", "left_pre", "left_fol", "right_pre", "right_fol"]
        return KIN + _sur(slots, quals=("dx", "dv"))
    if scope == "target_lane":
        left = KIN + _sur(["ego_pre", "ego_fol", "left_pre", "left_along", "left_fol"])
        right = KIN + _sur(["ego_pre", "ego_fol", "right_pre", "right_along", "right_fol"])
        return {"left": left, "right": right}
    raise ValueError(f"unknown scope {scope}")


# ---------------- classifier wrappers ----------------
def fit_classifier(X, y, kind="gbm", params=None):
    params = params or {}
    if kind == "gbm":
        m = HistGradientBoostingClassifier(**params)
    elif kind == "nn":
        m = MLPClassifier(**({"hidden_layer_sizes": (64, 32), "max_iter": 300,
                              "random_state": 0} | params))
    else:
        raise ValueError(f"unknown classifier {kind}")
    return m.fit(X, y)


def predict_proba_3class(model, X):
    """predict_proba re-ordered to columns [LK, LEFT, RIGHT] (0,1,2), filling
    absent classes with zeros."""
    p = model.predict_proba(X)
    cls = list(model.classes_)
    out = np.zeros((len(X), 3))
    for j, c in enumerate((0, 1, 2)):
        if c in cls:
            out[:, c] = p[:, cls.index(c)]
    return out


# ---------------- prior belief ----------------
def stationary_distribution(A, iters=2000, tol=1e-14):
    """Left eigenvector of row-stochastic A (long-run marginal), via power iter."""
    A = np.asarray(A, float)
    v = np.full(A.shape[0], 1.0 / A.shape[0])
    for _ in range(iters):
        nv = v @ A
        nv = nv / nv.sum()
        if np.max(np.abs(nv - v)) < tol:
            return nv
        v = nv
    return v


def resolve_b0(mode, A=None, base_rate=None, k=3):
    """Initial belief for the filter.
      uniform    -> non-informative (cancels in the first update)
      stationary -> long-run marginal of A
      base_rate  -> supplied empirical class frequencies (natural prior)
    """
    if mode == "uniform":
        return np.full(k, 1.0 / k)
    if mode == "stationary":
        return stationary_distribution(A)
    if mode == "base_rate":
        br = np.asarray(base_rate, float)
        return br / br.sum()
    raise ValueError(f"unknown b0 mode {mode}")


# ---------------- scaled likelihood + filter ----------------
def scaled_likelihood(proba, class_prior):
    """l(s) = P(s|obs) / P_train(s), proportional to the emission p(obs|s).
    proba: (m,3) posterior; class_prior: (3,). Returns (m,3) (unnormalised)."""
    prior = np.asarray(class_prior, float)
    prior = np.where(prior <= 0, _EPS, prior)
    return np.clip(proba, _EPS, None) / prior


def run_window(ll_win, A, b0=None):
    """Belief at the last frame of a contiguous window of scaled-likelihoods.
    ll_win: (L,K) for frames [t-w+1 .. t]; A: (K,K) row-stochastic. b0 defaults
    to uniform (which cancels in the first update); a non-uniform b0 acts as an
    informative prior and does not cancel."""
    K = ll_win.shape[1]
    b = np.full(K, 1.0 / K) if b0 is None else np.asarray(b0, float).copy()
    for i in range(len(ll_win)):
        if i > 0:
            b = b @ A                       # predict
        b = ll_win[i] * b                   # update
        s = b.sum()
        b = b / s if s > 0 else np.full(K, 1.0 / K)
    return b


def belief_at(ll_track, t, A, w, b0=None):
    """Filtered belief at frame t with bounded memory w (frames)."""
    K = ll_track.shape[1]
    if w <= 1:                              # single update from the prior b0
        prior = np.full(K, 1.0 / K) if b0 is None else np.asarray(b0, float)
        b = ll_track[t] * prior
        s = b.sum()
        return b / s if s > 0 else np.full(K, 1.0 / K)
    lo = max(0, t - w + 1)
    return run_window(ll_track[lo:t + 1], A, b0)


def filter_track(ll_track, A, w, b0=None):
    """Filtered belief for every frame of a track (n,K)."""
    return np.stack([belief_at(ll_track, t, A, w, b0) for t in range(len(ll_track))])


def windowed_beliefs(ll, rows, pos, w, A):
    """Vectorised ``belief_at`` for many frames at once (uniform b0).

    ll: (n,K) per-frame scaled likelihoods over the whole (track-contiguous) table;
    rows: global row indices of the query frames; pos: their position within their
    track (``ctx.pos_in_track[rows]``); w: window length in frames. Tracks must be
    stored contiguously in frame order (as in ``build_context``), so the window of
    row g is rows g-L..g with L = min(pos, w-1). Advances all query frames one
    window step at a time -- O(w) numpy passes instead of a Python loop per frame,
    and numerically identical to ``belief_at`` (verified in the revision scripts).
    """
    rows = np.asarray(rows); pos = np.asarray(pos)
    K = ll.shape[1]
    L = np.minimum(pos, max(w, 1) - 1)
    start = rows - L
    b = ll[start] / K
    s = b.sum(1, keepdims=True)
    b = np.where(s > 0, b / np.where(s > 0, s, 1), 1.0 / K)
    for i in range(1, int(L.max(initial=0)) + 1):
        act = L >= i
        nb = ll[start[act] + i] * (b[act] @ A)
        s = nb.sum(1, keepdims=True)
        b[act] = np.where(s > 0, nb / np.where(s > 0, s, 1), 1.0 / K)
    return b


def forward_filter(ll_track, A, b0=None):
    """Unbounded (full-history) recursive Bayes filter over a whole track, O(n).
    Belief is carried from the track start with no window reset -- so it bridges
    long dropout gaps (ll=uniform -> predict-only) via the transition dynamics,
    which a windowed filter or moving-average cannot. Returns belief per frame."""
    K = ll_track.shape[1]
    b = np.full(K, 1.0 / K) if b0 is None else np.asarray(b0, float).copy()
    out = np.empty_like(ll_track)
    for t in range(len(ll_track)):
        if t > 0:
            b = b @ A
        b = ll_track[t] * b
        s = b.sum()
        b = b / s if s > 0 else np.full(K, 1.0 / K)
        out[t] = b
    return out
