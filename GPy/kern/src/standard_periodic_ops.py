"""Pure NumPy standard periodic kernel primitives (CIP-0016 Phase 3).

Array-in / array-out functions with no ``Kern`` / ``paramz`` coupling.
``GPy.kern.StdPeriodic`` unwraps parameter values once and delegates here.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.

The kernel is

    k(x, y) = variance * exp(-0.5 * sum_i (sin(pi (x_i - y_i) / period_i) / lengthscale_i)^2)

``period`` and ``lengthscale`` have size 1 (shared) or ``input_dim`` (ARD).
The ARD flags only control the shape of the parameter gradients returned by
``gradients_params``; the kernel itself broadcasts either shape.
"""

from __future__ import annotations

import numpy as np

from ...util.backend import NUMPY, Backend, as_f64, as_scalar


def _pair_inputs(X, X2, backend):
    """Float64 ``X`` and ``X2``, with ``X2 = X`` when no second set is given."""
    X = as_f64(backend, X)
    X2 = X if X2 is None else as_f64(backend, X2)
    return X, X2


def K(X, variance, period, lengthscale, X2=None, backend: Backend = NUMPY):
    """Gram matrix of the standard periodic kernel, shape ``(n, m)``."""
    xp = backend.xp
    X, X2 = _pair_inputs(X, X2, backend)
    period = as_f64(backend, period)
    lengthscale = as_f64(backend, lengthscale)
    base = np.pi * (X[:, None, :] - X2[None, :, :]) / period
    exp_dist = xp.exp(-0.5 * xp.sum(xp.square(xp.sin(base) / lengthscale), axis=-1))
    return as_scalar(backend, variance) * exp_dist


def kdiag(n, variance, backend: Backend = NUMPY):
    """Diagonal of the Gram matrix: the variance, repeated ``n`` times."""
    xp = backend.xp
    return xp.full(int(n), as_scalar(backend, variance), dtype=xp.float64)


def gradients_X(dL_dK, X, X2, variance, period, lengthscale, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``X``, shape ``(n, d)``.

    When ``X2`` is ``None`` the kernel is symmetric, so ``dL_dK`` is symmetrised
    and the gradient flows through both arguments.
    """
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    X = as_f64(backend, X)
    Kmat = K(X, variance, period, lengthscale, X2=X2, backend=backend)
    if X2 is None:
        dL_dK = dL_dK + dL_dK.T
        X2 = X
    else:
        X2 = as_f64(backend, X2)
    period = as_f64(backend, period)
    lengthscale = as_f64(backend, lengthscale)
    diff = X[:, None, :] - X2[None, :, :]
    terms = (dL_dK * Kmat)[:, :, None] * xp.sin(2.0 * np.pi / period * diff) / (2.0 * xp.square(lengthscale) * period)
    return -np.pi * xp.sum(terms, axis=1)


def gradients_params(dL_dK, X, X2, variance, period, lengthscale, ARD1=False, ARD2=False, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dK * K)`` with respect to the three parameters.

    Returns ``(d_variance, d_period, d_lengthscale)``. ``d_variance`` is a scalar.
    ``d_period`` and ``d_lengthscale`` are arrays of shape ``(input_dim,)`` when
    ``ARD1`` / ``ARD2`` is true, and scalars otherwise.
    """
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    X, X2 = _pair_inputs(X, X2, backend)
    var = as_scalar(backend, variance)
    period = as_f64(backend, period)
    lengthscale = as_f64(backend, lengthscale)

    base = np.pi * (X[:, None, :] - X2[None, :, :]) / period
    sin_base = xp.sin(base)
    exp_dist = xp.exp(-0.5 * xp.sum(xp.square(sin_base / lengthscale), axis=-1))
    weighted = exp_dist * dL_dK

    # d/d period_i of the per-dimension factor, times the variance.
    dwl = var * (1.0 / xp.square(lengthscale)) * sin_base * xp.cos(base) * (base / period)
    # d/d lengthscale_i of the per-dimension factor, times the variance.
    dl = var * xp.square(sin_base) / xp.power(lengthscale, 3)

    d_variance = xp.sum(weighted)
    d_period = _reduce_gradient(dwl, weighted, ARD1, xp)
    d_lengthscale = _reduce_gradient(dl, weighted, ARD2, xp)
    return d_variance, d_period, d_lengthscale


def _reduce_gradient(term, weighted, ard, xp):
    """Reduce a per-dimension gradient term: one entry per dimension if ``ard``, else one total."""
    if ard:
        return xp.sum(term * weighted[:, :, None], axis=(0, 1))
    return xp.sum(xp.sum(term, axis=-1) * weighted)
