"""Pure NumPy primitives for the Wiener velocity kernel (CIP-0018 Phase 1, following CIP-0016).

With ``a`` the smaller and ``b`` the larger of ``|x|`` and ``|y|``, the kernel is
``variance * (a^3 / 3 + (b - a) a^2 / 2)`` when ``x`` and ``y`` have the same sign,
and zero otherwise (two independent motions for positive and negative times).

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

from ...util.backend import NUMPY, Backend, as_f64, as_scalar


def _unscaled(X, X2, backend):
    xp = backend.xp
    X = as_f64(backend, X)
    X2T = X.T if X2 is None else as_f64(backend, X2).T
    smaller = xp.fmin(xp.abs(X), xp.abs(X2T))
    return xp.where(xp.sign(X) == xp.sign(X2T), smaller**3 / 3.0 + xp.abs(X - X2T) * smaller**2 / 2.0, 0.0)


def wiener_velocity_K(X, variance, X2=None, backend: Backend = NUMPY):
    """Gram matrix, shape ``(n, m)``."""
    return as_scalar(backend, variance) * _unscaled(X, X2, backend)


def wiener_velocity_kdiag(X, variance, backend: Backend = NUMPY):
    """Diagonal ``variance * |x|^3 / 3``, shape ``(n,)``."""
    xp = backend.xp
    return as_scalar(backend, variance) * xp.abs(xp.reshape(as_f64(backend, X), (-1,))) ** 3 / 3.0


def wiener_velocity_gradient_variance(dL_dK, X, X2=None, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``variance``."""
    return backend.xp.sum(as_f64(backend, dL_dK) * _unscaled(X, X2, backend))


def wiener_velocity_gradient_variance_diag(dL_dKdiag, X, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dKdiag * Kdiag)`` with respect to ``variance``."""
    return backend.xp.sum(as_f64(backend, dL_dKdiag) * wiener_velocity_kdiag(X, 1.0, backend=backend))


def wiener_velocity_gradients_X(dL_dK, X, X2, variance, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` for ``X``, shape ``(n, 1)``."""
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    X = as_f64(backend, X)
    if X2 is None:
        dL_dK, X2 = dL_dK + dL_dK.T, X
    X2T = as_f64(backend, X2).T
    a, b = xp.abs(X), xp.abs(X2T)
    dK = xp.where(a < b, a * b - a**2 / 2.0, b**2 / 2.0)
    dK = xp.where(xp.sign(X) == xp.sign(X2T), dK * xp.sign(X), 0.0)
    return as_scalar(backend, variance) * xp.sum(dL_dK * dK, axis=1)[:, None]


def wiener_velocity_gradients_X_diag(dL_dKdiag, X, variance, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dKdiag * Kdiag)`` for ``X``, shape ``(n, 1)``."""
    xp = backend.xp
    X = as_f64(backend, X)
    return as_scalar(backend, variance) * as_f64(backend, dL_dKdiag)[:, None] * xp.abs(X) * X
