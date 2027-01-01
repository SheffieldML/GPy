"""Pure NumPy primitives for the 1-D Brownian motion kernel (CIP-0016 Phase 3).

``k(x, y) = variance * min(|x|, |y|)`` when ``x`` and ``y`` have the same sign,
and zero otherwise (two independent motions for positive and negative times).

The covariance has a kink where ``x = y``. There the gradient for ``x`` is the mean of
the values on either side. The gradient of the diagonal then follows from that of the
full covariance.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

from ...util.backend import NUMPY, Backend, as_f64, as_scalar


def _unscaled(X, X2, backend):
    """``min(|x|, |y|)`` where the signs agree, else zero, without the variance."""
    xp = backend.xp
    X = as_f64(backend, X)
    X2T = X.T if X2 is None else as_f64(backend, X2).T
    same_sign = xp.sign(X) == xp.sign(X2T)
    return xp.where(same_sign, xp.fmin(xp.abs(X), xp.abs(X2T)), 0.0)


def brownian_K(X, variance, X2=None, backend: Backend = NUMPY):
    """Brownian Gram matrix, shape ``(n, m)``."""
    return as_scalar(backend, variance) * _unscaled(X, X2, backend)


def brownian_kdiag(X, variance, backend: Backend = NUMPY):
    """Diagonal ``variance * |x|`` for each (one-dimensional) input."""
    xp = backend.xp
    return as_scalar(backend, variance) * xp.abs(xp.reshape(as_f64(backend, X), (-1,)))


def brownian_gradient_variance(dL_dK, X, X2=None, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``variance``."""
    return backend.xp.sum(as_f64(backend, dL_dK) * _unscaled(X, X2, backend))


def brownian_gradient_variance_diag(dL_dKdiag, X, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dKdiag * Kdiag)`` with respect to ``variance``."""
    return backend.xp.sum(as_f64(backend, dL_dKdiag) * brownian_kdiag(X, 1.0, backend=backend))


def brownian_gradients_X(dL_dK, X, X2, variance, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` for ``X``, shape ``(n, 1)``."""
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    X = as_f64(backend, X)
    if X2 is None:
        dL_dK, X2 = dL_dK + dL_dK.T, X
    X2T = as_f64(backend, X2).T
    # One where |x| is the smaller, a half where the two are equal, and zero elsewhere.
    share = 0.5 * (1.0 + xp.sign(xp.abs(X2T) - xp.abs(X)))
    dK = xp.where(xp.sign(X) == xp.sign(X2T), share * xp.sign(X), 0.0)
    return as_scalar(backend, variance) * xp.sum(dL_dK * dK, axis=1)[:, None]


def brownian_gradients_X_diag(dL_dKdiag, X, variance, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dKdiag * Kdiag)`` for ``X``, shape ``(n, 1)``."""
    X = as_f64(backend, X)
    return as_scalar(backend, variance) * as_f64(backend, dL_dKdiag)[:, None] * backend.xp.sign(X)
