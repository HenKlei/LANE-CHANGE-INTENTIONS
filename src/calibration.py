"""Post-hoc calibration for the intention filter.

Temperature scaling of the 3-class belief (argmax-preserving). Plus three binary
calibrators -- pure isotonic regression, beta calibration, and inductive
Venn-Abers -- each turned into a 3-class calibrator through ONE shared one-vs-rest
+ normalise wrapper (`calibrate_multiclass`), so the multiclass extension is
identical across methods and only the binary map differs. Venn-Abers additionally
returns a per-class probability interval (second-order uncertainty).
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-12


# ---------------- temperature scaling (multiclass, argmax-preserving) ----------------
def _logits(beliefs):
    return np.log(np.clip(beliefs, EPS, None))


def apply_temperature(beliefs, T):
    """Softmax(log(beliefs)/T). T>0 preserves argmax (accuracy unchanged)."""
    return softmax(_logits(beliefs) / T, axis=1)


def fit_temperature(beliefs, y):
    """Fit a single temperature T minimising multiclass NLL on (beliefs, y)."""
    z = _logits(beliefs)
    yi = np.asarray(y, int)
    idx = np.arange(len(yi))

    def nll(T):
        p = softmax(z / max(T, 1e-3), axis=1)
        return -np.mean(np.log(np.clip(p[idx, yi], EPS, None)))

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


# ---------------- inductive Venn-Abers (binary) ----------------
def venn_abers_binary(s_cal, y_cal, s_test):
    """Inductive Venn-Abers on binary scores. For each test score, refit isotonic
    with the point pinned to 0 and to 1; returns (p_lo, p_hi, p_cal) where
    p_cal = p1 / (1 - p0 + p1) is the merged calibrated probability."""
    s_cal = np.asarray(s_cal, float); y_cal = np.asarray(y_cal, float)
    s_test = np.asarray(s_test, float)
    p_lo = np.empty(len(s_test)); p_hi = np.empty(len(s_test)); p_cal = np.empty(len(s_test))
    for i, s in enumerate(s_test):
        ir0 = IsotonicRegression(out_of_bounds="clip").fit(np.append(s_cal, s),
                                                           np.append(y_cal, 0.0))
        ir1 = IsotonicRegression(out_of_bounds="clip").fit(np.append(s_cal, s),
                                                           np.append(y_cal, 1.0))
        p0 = float(ir0.predict([s])[0]); p1 = float(ir1.predict([s])[0])
        p_lo[i], p_hi[i] = min(p0, p1), max(p0, p1)
        p_cal[i] = p1 / (1 - p0 + p1) if (1 - p0 + p1) > 0 else p1
    return p_lo, p_hi, p_cal


# ---------------- other binary calibrators (same signature as VA) ----------------
def isotonic_binary(s_cal, y_cal, s_test):
    """Pure isotonic regression -- the point map that Venn-Abers is built on."""
    ir = IsotonicRegression(out_of_bounds="clip").fit(np.asarray(s_cal, float),
                                                      np.asarray(y_cal, float))
    return ir.predict(np.asarray(s_test, float))


def beta_binary(s_cal, y_cal, s_test, eps=1e-6):
    """Beta calibration (Kull et al., 2017): logistic regression on the log-odds
    features [ln s, ln(1-s)] of the score."""
    sc = np.clip(np.asarray(s_cal, float), eps, 1 - eps)
    st = np.clip(np.asarray(s_test, float), eps, 1 - eps)
    yc = np.asarray(y_cal, int)
    if len(np.unique(yc)) < 2:                          # degenerate calibration column
        return np.full(len(st), float(yc.mean()))
    Fc = np.column_stack([np.log(sc), np.log(1 - sc)])
    Ft = np.column_stack([np.log(st), np.log(1 - st)])
    lr = LogisticRegression().fit(Fc, yc)
    return lr.predict_proba(Ft)[:, 1]


def venn_abers_point_binary(s_cal, y_cal, s_test):
    """Venn-Abers merged point probability only (drops the interval)."""
    return venn_abers_binary(s_cal, y_cal, s_test)[2]


# ---------------- shared one-vs-rest + normalise (IDENTICAL for every method) ----------------
def _ovr_normalize(p):
    Z = p.sum(1, keepdims=True)
    return np.divide(p, Z, out=np.full_like(p, 1.0 / p.shape[1]), where=Z > 0)


def calibrate_multiclass(binary_cal, scores_cal, y_cal, scores_test, classes=(0, 1, 2)):
    """3-class calibration: apply ``binary_cal`` one-vs-rest per class, then
    normalise. The SAME wrapper serves isotonic, beta and Venn-Abers (point), so the
    multiclass extension is identical across methods -- only ``binary_cal`` differs.
    ``binary_cal(s_cal, y_indicator, s_test) -> calibrated p_test`` (shape (n,))."""
    scores_cal = np.asarray(scores_cal, float); scores_test = np.asarray(scores_test, float)
    y_cal = np.asarray(y_cal, int)
    p = np.column_stack([binary_cal(scores_cal[:, j], (y_cal == c).astype(int),
                                    scores_test[:, j]) for j, c in enumerate(classes)])
    return _ovr_normalize(p)


# ---------------- multiclass Venn-Abers (same OvR+normalise, plus intervals) ----------------
def venn_abers_multiclass(scores_cal, y_cal, scores_test, classes=(0, 1, 2)):
    """3-class calibration by one-vs-rest inductive Venn-Abers + normalisation.

    scores_cal / scores_test: (n, K) per-class scores (e.g. the filtered belief or
    the per-frame posterior), column j = class ``classes[j]``. y_cal: (n,) int
    labels. For each class we run ``venn_abers_binary`` on that column vs the
    indicator 1[y==c], giving a per-class interval [p_lo, p_hi] and point p_c;
    the point probabilities are then normalised across classes to a proper
    distribution. Returns (p_norm (n,K), p_lo (n,K), p_hi (n,K)). The distribution-
    free guarantee is per-class *before* normalisation; the intervals carry the
    second-order uncertainty."""
    scores_cal = np.asarray(scores_cal, float); scores_test = np.asarray(scores_test, float)
    y_cal = np.asarray(y_cal, int)
    K = len(classes); nt = len(scores_test)
    p_lo = np.zeros((nt, K)); p_hi = np.zeros((nt, K)); p_pt = np.zeros((nt, K))
    for j, c in enumerate(classes):
        lo, hi, cal = venn_abers_binary(scores_cal[:, j], (y_cal == c).astype(int),
                                        scores_test[:, j])
        p_lo[:, j], p_hi[:, j], p_pt[:, j] = lo, hi, cal
    return _ovr_normalize(p_pt), p_lo, p_hi     # same normalise as calibrate_multiclass
