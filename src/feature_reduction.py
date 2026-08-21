"""Feature reduction + a genuinely generative per-class GMM emission.

This module supports Iteration 5: comparing two ways to feed a high-dimensional
observation vector into the intention filter --

  (A) reduce the dimension so a per-class GMM is tractable, giving the emission
      p(obs|s) *directly* (no scaled-likelihood trick; the transition matrix A
      supplies the dynamics/prior), and
  (B) keep the full dimension with a discriminative GBM + scaled-likelihood.

The two are expected to be comparable on clean data. The genuine differentiator
is *missing data*: a generative GMM can **marginalise out** absent feature
dimensions analytically (drop the rows/cols of each Gaussian component's
mean/covariance), whereas a discriminative model must impute them. That is what
``GenerativeGMM.likelihood_marginal`` provides, and it is why the GMM must live in
the *input* feature space (a subset of columns) -- an LDA/PCA projection mixes
columns and destroys the clean marginalisation.

The GMM feature subset is the hand-crafted `compact` scope (16 features); automatic
selection (mutual information, mRMR) was evaluated but did not beat it, so no
feature-selection code lives here.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

STATES = (0, 1, 2)  # LK, LEFT, RIGHT
_LOG2PI = np.log(2.0 * np.pi)
_EPS = 1e-12


# ---------------- generative per-class GMM ----------------
def _mvn_logpdf(X, mean, cov):
    """Log density of N(mean, cov) at rows of X (n,k). cov is (k,k) SPD."""
    k = mean.shape[0]
    if k == 0:                                  # no observed dims -> constant
        return np.zeros(len(X))
    L = cholesky(cov, lower=True)               # cov = L L^T
    diff = (X - mean).T                          # (k, n)
    z = solve_triangular(L, diff, lower=True)    # (k, n)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    quad = np.sum(z * z, axis=0)                 # (n,)
    return -0.5 * (k * _LOG2PI + logdet + quad)


class GenerativeGMM:
    """One full-covariance ``GaussianMixture`` per class on standardised features.

    ``.likelihood`` is the emission the filter consumes (proportional to p(obs|s),
    no prior). ``.posterior`` multiplies by the class prior and normalises (the
    raw ``w<=0`` baseline). ``.likelihood_marginal`` integrates out the feature
    dimensions flagged absent in a per-row present-mask -- the missing-data
    capability a discriminative classifier cannot offer.
    """

    def __init__(self, n_components=2, cov_type="full", reg_covar=1e-4,
                 random_state=0):
        self.n_components = n_components
        self.cov_type = cov_type
        self.reg_covar = reg_covar
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, int)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        self.prior_ = np.array([(y == c).mean() for c in STATES])
        self.gms_ = {}
        for c in STATES:
            Xc = Xs[y == c]
            gm = GaussianMixture(self.n_components, covariance_type=self.cov_type,
                                 reg_covar=self.reg_covar,
                                 random_state=self.random_state)
            self.gms_[c] = gm.fit(Xc)
        self.d_ = X.shape[1]
        return self

    def _class_logdens(self, Xs):
        """Full-joint class-conditional log-densities (n,3) on standardised Xs."""
        return np.column_stack([self.gms_[c].score_samples(Xs) for c in STATES])

    def likelihood(self, X):
        """Emission (n,3) proportional to p(obs|s): stabilised exp of log-density."""
        ld = self._class_logdens(self.scaler_.transform(np.asarray(X, float)))
        return np.exp(ld - ld.max(1, keepdims=True))

    def posterior(self, X, prior=None):
        """Normalised class posterior (n,3) = likelihood * prior."""
        prior = self.prior_ if prior is None else np.asarray(prior, float)
        p = self.likelihood(X) * np.clip(prior, _EPS, None)
        return p / p.sum(1, keepdims=True)

    def likelihood_marginal(self, X, present_mask):
        """Emission (n,3) with absent dims marginalised out per row.

        present_mask: (n,d) boolean -- True where the feature is observed. For a
        row with observed set S, the marginal density of class c is the same
        mixture restricted to S (means[:,S], cov[S,S]). Rows sharing a mask are
        grouped so each distinct pattern is factorised once. A full mask makes
        this identical to ``likelihood`` (marginal over all dims = joint).
        """
        X = np.asarray(X, float)
        present_mask = np.asarray(present_mask, bool)
        Xs = self.scaler_.transform(X)
        ld = np.zeros((len(X), 3))
        # group rows by identical present pattern
        keys = np.packbits(present_mask, axis=1)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        for g in np.unique(inv):
            rows = np.where(inv == g)[0]
            S = np.where(present_mask[rows[0]])[0]
            Xg = Xs[np.ix_(rows, S)]
            for ci, c in enumerate(STATES):
                gm = self.gms_[c]
                comp = np.empty((self.n_components, len(rows)))
                for k in range(self.n_components):
                    mu = gm.means_[k, S]
                    cov = gm.covariances_[k][np.ix_(S, S)]
                    comp[k] = np.log(gm.weights_[k] + _EPS) + _mvn_logpdf(Xg, mu, cov)
                ld[rows, ci] = _logsumexp_rows(comp.T)
        return np.exp(ld - ld.max(1, keepdims=True))


def _logsumexp_rows(A):
    """logsumexp over axis 1 of (n,K)."""
    m = A.max(1, keepdims=True)
    return (m[:, 0] + np.log(np.sum(np.exp(A - m), axis=1) + _EPS))


def class_conditioning(gmm):
    """Per-class covariance condition numbers (max over components).

    Evidence for the 'conditioning, not dimension' claim: a healthy reduced-space
    GMM has moderate condition numbers; the 28-D fit collapsed (near-singular).
    """
    out = {}
    for c in STATES:
        conds = [np.linalg.cond(cov) for cov in gmm.gms_[c].covariances_]
        out[c] = float(max(conds))
    return out


