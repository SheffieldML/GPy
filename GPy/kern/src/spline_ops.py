"""Pure NumPy primitives for the linear spline kernel (CIP-0016 Phase 3).

The kernel has two parameters: ``variance`` (entering as ``variance**2``) and
``c``, which sets the stiffness of the fit. Inputs are one-dimensional and
are expected to lie in the interval used by the kernel's centring at ``-8``.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

from ...util.backend import NUMPY, Backend, as_f64, as_scalar


def _terms(X, X2, backend):
    """The three terms of the kernel, each of shape ``(n, m)``."""
    X = as_f64(backend, X)
    X2T = X.T if X2 is None else as_f64(backend, X2).T
    term1 = (X + 8.0) * (X2T + 8.0) / 16.0
    term2 = backend.xp.abs((X - X2T) / 16.0) ** 3
    term3 = ((X + 8.0) / 16.0) ** 3 + ((X2T + 8.0) / 16.0) ** 3
    return term1, term2, term3


def spline_K(X, variance, c, X2=None, backend: Backend = NUMPY):
    """Spline Gram matrix, shape ``(n, m)``."""
    term1, term2, term3 = _terms(X, X2, backend)
    cc = as_scalar(backend, c)
    return as_scalar(backend, variance) ** 2 * (1.0 + (1.0 + cc) * term1 + cc / 3.0 * (term2 - term3))


def spline_kdiag(X, variance, c, backend: Backend = NUMPY):
    """Diagonal of the spline Gram matrix, shape ``(n,)``."""
    X = as_f64(backend, X)
    term1 = (X + 8.0) ** 2 / 16.0
    term3 = 2.0 * ((X + 8.0) / 16.0) ** 3
    cc = as_scalar(backend, c)
    return (as_scalar(backend, variance) ** 2 * (1.0 + (1.0 + cc) * term1 - cc / 3.0 * term3))[:, 0]


def spline_gradients_params(dL_dK, X, X2, variance, c, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dK * K)`` with respect to ``(variance, c)``, both scalars."""
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    term1, term2, term3 = _terms(X, X2, backend)
    var = as_scalar(backend, variance)
    cc = as_scalar(backend, c)
    d_variance = xp.sum(dL_dK * (2.0 * var * (1.0 + (1.0 + cc) * term1 + cc / 3.0 * (term2 - term3))))
    d_c = xp.sum(dL_dK * (var**2 * (term1 + 1.0 / 3.0 * (term2 - term3))))
    return d_variance, d_c


def spline_gradients_params_diag(dL_dKdiag, X, variance, c, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dKdiag * Kdiag)`` with respect to ``(variance, c)``, both scalars."""
    xp = backend.xp
    dL_dKdiag = as_f64(backend, dL_dKdiag)
    X = as_f64(backend, X)[:, 0]
    var = as_scalar(backend, variance)
    d_variance = xp.sum(dL_dKdiag * spline_kdiag(X[:, None], variance, c, backend=backend)) * 2.0 / var
    d_c = var**2 * xp.sum(dL_dKdiag * ((X + 8.0) ** 2 / 16.0 - 2.0 / 3.0 * ((X + 8.0) / 16.0) ** 3))
    return d_variance, d_c


def spline_gradients_X(dL_dK, X, X2, variance, c, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` for ``X``, shape ``(n, 1)``."""
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    X = as_f64(backend, X)
    if X2 is None:
        dL_dK, X2 = dL_dK + dL_dK.T, X
    X2T = as_f64(backend, X2).T
    cc = as_scalar(backend, c)
    u = (X - X2T) / 16.0
    dK = (1.0 + cc) * (X2T + 8.0) / 16.0 + cc / 16.0 * (xp.abs(u) * u - ((X + 8.0) / 16.0) ** 2)
    return as_scalar(backend, variance) ** 2 * xp.sum(dL_dK * dK, axis=1)[:, None]


def spline_gradients_X_diag(dL_dKdiag, X, variance, c, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dKdiag * Kdiag)`` for ``X``, shape ``(n, 1)``."""
    X = as_f64(backend, X)
    cc = as_scalar(backend, c)
    dKdiag = (1.0 + cc) * (X + 8.0) / 8.0 - cc / 8.0 * ((X + 8.0) / 16.0) ** 2
    return as_scalar(backend, variance) ** 2 * as_f64(backend, dL_dKdiag)[:, None] * dKdiag
