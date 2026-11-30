"""Pure NumPy primitives for the 1-D Brownian motion kernel (CIP-0016 Phase 3).

``k(x, y) = variance * min(|x|, |y|)`` when ``x`` and ``y`` have the same sign,
and zero otherwise (two independent motions for positive and negative times).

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
