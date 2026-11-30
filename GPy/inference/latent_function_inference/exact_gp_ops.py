"""Pure NumPy exact-GP inference primitives (CIP-000F Stage 2, CIP-0016 Phase 4c).

Array-in / array-out helpers with no ``Model`` / ``Kern`` / ``paramz`` coupling.
``ExactGaussianInference.inference`` unwraps parameters and delegates here.

``condition`` returns the log marginal and an explicit conditioned state (a tuple of
arrays, rule R7). ``predict`` computes the latent predictive from that state, using
only the Cholesky factor. ``log_marginal_and_gradients`` keeps its signature and its
gradients, and is built on ``condition``.
"""

from __future__ import annotations

import numpy as np

from typing import Any, NamedTuple

from ...util.backend import NUMPY, Backend, as_f64

log_2_pi = np.log(2 * np.pi)


class ExactConditionedState(NamedTuple):
    """Conditioned exact-GP posterior (CIP-0016 rule R7): a tuple of arrays.

    ``L`` is the lower Cholesky factor of ``K + (noise + jitter) I``. ``alpha`` is
    ``(K + noise I)^{-1} Y`` with shape ``(N, D)``. ``log_det`` is ``log |K + noise I|``,
    a scalar.
    """

    L: Any  # (N, N), lower
    alpha: Any  # (N, D)
    log_det: Any  # scalar


def condition(K, Y, noise_variance, jitter=1e-8, backend: Backend = NUMPY):
    """Exact GP log marginal likelihood and conditioned state from plain arrays.

    Parameters are as in ``log_marginal_and_gradients``. Returns
    ``(log_marginal, ExactConditionedState)``.
    """
    xp = backend.xp
    K = as_f64(backend, K)
    Y = as_f64(backend, Y)
    if Y.ndim == 1:
        Y = Y[:, None]
    # Broadcasting, not first-element extraction: noise may be per-observation.
    Ky = K + (as_f64(backend, noise_variance) + jitter) * xp.eye(K.shape[0])
    LW = backend.cholesky(Ky)
    alpha = backend.cho_solve(LW, Y)
    W_logdet = 2.0 * xp.sum(xp.log(xp.diagonal(LW)))
    log_marginal = 0.5 * (-Y.size * log_2_pi - Y.shape[1] * W_logdet - xp.sum(alpha * Y))
    # Not wrapped in float(): that would fail on a JAX tracer. NumPy returns np.float64.
    return log_marginal, ExactConditionedState(LW, alpha, W_logdet)


def predict(state, Kxz, Kxx_diag, backend: Backend = NUMPY):
    """Latent predictive mean ``(n, D)`` and variance ``(n,)`` at new inputs.

    ``Kxz`` is ``(n, N)``, the covariance between the new and the training inputs, and
    ``Kxx_diag`` is ``(n,)``. The variance is latent (no observation noise):
    ``Kxx - ||L^{-1} Kzx||^2``, so ``state`` needs only the Cholesky factor.
    """
    xp = backend.xp
    Kxz = as_f64(backend, Kxz)
    Kxx_diag = as_f64(backend, Kxx_diag)
    mean = Kxz @ state.alpha
    V = backend.solve_triangular(state.L, Kxz.T)  # (N, n)
    var = Kxx_diag - xp.sum(V * V, axis=0)
    return mean, var


def log_marginal_and_gradients(K, Y, noise_variance, jitter=1e-8, backend: Backend = NUMPY):
    """Exact GP log marginal likelihood and kernel gradients from plain arrays.

    Parameters
    ----------
    K : array_like, shape (N, N)
        Prior covariance (without observation noise).
    Y : array_like, shape (N, D)
        Observations (mean already subtracted if a mean function is used).
    noise_variance : float or array_like broadcastable to the diagonal
        Gaussian observation noise variance.
    jitter : float
        Diagonal jitter added with the noise (matches historical GPy path).

    Returns
    -------
    log_marginal : float
    dL_dK : ndarray, shape (N, N)
        Gradient of the log marginal wrt ``K``.
    alpha : ndarray, shape (N, D)
        Posterior woodbury vector (``K_y^{-1} Y``).
    woodbury_chol : ndarray
        Cholesky factor of ``K + noise + jitter``.
    Wi : ndarray, shape (N, N)
        Inverse of ``K + noise + jitter``.
    """
    K = as_f64(backend, K)
    Y = as_f64(backend, Y)
    if Y.ndim == 1:
        Y = Y[:, None]
    log_marginal, state = condition(K, Y, noise_variance, jitter=jitter, backend=backend)
    Wi = backend.chol_inverse(state.L)
    dL_dK = 0.5 * (state.alpha @ state.alpha.T - Y.shape[1] * Wi)
    return log_marginal, dL_dK, state.alpha, state.L, Wi


class ExactExtras(NamedTuple):
    """Intermediates returned alongside the exact-GP log marginal (CIP-0016 rule R7)."""

    K: Any
    dL_dK: Any
    alpha: Any
    woodbury_chol: Any
    Wi: Any


def rbf_log_marginal(X, Y, kernel_variance, lengthscale, noise_variance, ARD=False, X2=None, backend: Backend = NUMPY):
    """Exact GP LML for an RBF prior using only ndarray inputs.

    Suitable as a Stage 2 / Stage 2T seed: no GPy model or ``Param`` required.
    """
    from ...kern.src import rbf_ops

    if X2 is not None:
        raise ValueError("training LML uses a single design matrix X")
    K = rbf_ops.K(X, kernel_variance, lengthscale, X2=None, ARD=ARD, backend=backend)
    log_marginal, dL_dK, alpha, LW, Wi = log_marginal_and_gradients(K, Y, noise_variance, backend=backend)
    return log_marginal, ExactExtras(K, dL_dK, alpha, LW, Wi)
