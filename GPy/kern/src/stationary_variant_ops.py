"""Pure NumPy primitives for the stationary kernel variants (CIP-0016 Phase 3).

Covers Cosine, Sinc, ExpQuadCosine (spectral mixture) and RatQuad. Each takes
the scaled distance ``r`` and the kernel's own parameters, and returns
``k(r)``, its derivative with respect to ``r``, and, where the kernel has one,
the derivative with respect to its extra parameter (``period`` or ``power``).

The variance and lengthscale chain rule stays in ``Stationary``, which calls
``dk_dr``. Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

import numpy as np

from ...util.backend import NUMPY, Backend, as_f64, as_scalar

_TWO_PI = 2.0 * np.pi


def cosine_k_of_r(r, variance, backend: Backend = NUMPY):
    """Cosine covariance: ``variance * cos(r)``."""
    xp = backend.xp
    return as_scalar(backend, variance) * xp.cos(as_f64(backend, r))


def cosine_dk_dr(r, variance, backend: Backend = NUMPY):
    """Derivative of the cosine covariance wrt ``r``: ``-variance * sin(r)``."""
    xp = backend.xp
    return -as_scalar(backend, variance) * xp.sin(as_f64(backend, r))


def cosine_dk2_drdr(r, variance, backend: Backend = NUMPY):
    """Second derivative of the cosine covariance wrt ``r``: ``-variance * cos(r)``."""
    return -cosine_k_of_r(r, variance, backend=backend)


def sinc_k_of_r(r, variance, backend: Backend = NUMPY):
    """Sinc covariance: ``variance * sinc(2 r)`` with ``sinc(x) = sin(pi x) / (pi x)``."""
    xp = backend.xp
    return as_scalar(backend, variance) * xp.sinc(2.0 * as_f64(backend, r))


def sinc_dk_dr(r, variance, backend: Backend = NUMPY):
    """Derivative of the sinc covariance wrt ``r``.

    Near ``r = 0`` the exact expression is 0/0, so a small-angle value is used there.
    The division is done on a safe denominator so that no NaN reaches the gradient.
    """
    xp = backend.xp
    r = as_f64(backend, r)
    var = as_scalar(backend, variance)
    small = -var * 4.0 / 3.0 * np.pi**2 * r
    mask = xp.abs(r) >= 1e-5
    safe_r = xp.where(mask, r, 1.0)
    exact = var * (xp.cos(_TWO_PI * r) - xp.sinc(2.0 * r)) / safe_r
    return xp.where(mask, exact, small)


def sinc_dk2_drdr(r, variance, backend: Backend = NUMPY):
    """Second derivative of the sinc covariance wrt ``r``.

    The exact expression loses its digits near ``r = 0``, so a series is used there.
    """
    xp = backend.xp
    u = _TWO_PI * as_f64(backend, r)
    u2 = xp.square(u)
    mask = xp.abs(u) >= 0.1
    safe_u = xp.where(mask, u, 1.0)
    sin_u = xp.sin(safe_u) / safe_u
    exact = 2.0 * (sin_u - xp.cos(safe_u)) / xp.square(safe_u) - sin_u
    series = -1.0 / 3.0 + u2 * (1.0 / 10.0 - u2 * (1.0 / 168.0 - u2 / 6480.0))
    return as_scalar(backend, variance) * _TWO_PI**2 * xp.where(mask, exact, series)


def expquadcos_k_of_r(r, variance, period, backend: Backend = NUMPY):
    """Spectral mixture kernel: ``variance * exp(-2 pi^2 r^2) * cos(2 pi r / period)``."""
    xp = backend.xp
    r = as_f64(backend, r)
    return (
        as_scalar(backend, variance) * xp.exp(-2.0 * np.pi**2 * r**2) * xp.cos(_TWO_PI * r / as_scalar(backend, period))
    )


def expquadcos_dk_dr(r, variance, period, backend: Backend = NUMPY):
    """Derivative of the spectral mixture kernel wrt ``r``."""
    xp = backend.xp
    r = as_f64(backend, r)
    var = as_scalar(backend, variance)
    per = as_scalar(backend, period)
    k = expquadcos_k_of_r(r, var, per, backend=backend)
    return -4.0 * np.pi**2 * r * k - var * _TWO_PI / per * xp.exp(-2.0 * np.pi**2 * r**2) * xp.sin(_TWO_PI * r / per)


def expquadcos_dk2_drdr(r, variance, period, backend: Backend = NUMPY):
    """Second derivative of the spectral mixture kernel wrt ``r``."""
    xp = backend.xp
    r = as_f64(backend, r)
    a = _TWO_PI**2
    w = _TWO_PI / as_scalar(backend, period)
    terms = (xp.square(a * r) - a - w**2) * xp.cos(w * r) + 2.0 * a * w * r * xp.sin(w * r)
    return as_scalar(backend, variance) * xp.exp(-0.5 * a * xp.square(r)) * terms


def expquadcos_dk_dperiod(r, variance, period, backend: Backend = NUMPY):
    """Derivative of the spectral mixture kernel wrt ``period`` (elementwise, same shape as ``r``)."""
    xp = backend.xp
    r = as_f64(backend, r)
    var = as_scalar(backend, variance)
    per = as_scalar(backend, period)
    return var * _TWO_PI * r / per**2 * xp.exp(-2.0 * np.pi**2 * r**2) * xp.sin(_TWO_PI * r / per)


def ratquad_k_of_r(r, variance, power, backend: Backend = NUMPY):
    """Rational quadratic kernel: ``variance * (1 + r^2 / 2)^(-power)``."""
    xp = backend.xp
    r2 = xp.square(as_f64(backend, r))
    return as_scalar(backend, variance) * xp.exp(-as_scalar(backend, power) * xp.log1p(r2 / 2.0))


def ratquad_dk_dr(r, variance, power, backend: Backend = NUMPY):
    """Derivative of the rational quadratic kernel wrt ``r``."""
    xp = backend.xp
    r = as_f64(backend, r)
    r2 = xp.square(r)
    var = as_scalar(backend, variance)
    alpha = as_scalar(backend, power)
    return -var * alpha * r * xp.exp(-(alpha + 1.0) * xp.log1p(r2 / 2.0))


def ratquad_dk2_drdr(r, variance, power, backend: Backend = NUMPY):
    """Second derivative of the rational quadratic kernel wrt ``r``."""
    xp = backend.xp
    r2 = xp.square(as_f64(backend, r))
    alpha = as_scalar(backend, power)
    decay = xp.exp(-(alpha + 1.0) * xp.log1p(r2 / 2.0))
    return as_scalar(backend, variance) * alpha * decay * ((alpha + 1.0) * r2 / (1.0 + r2 / 2.0) - 1.0)


def ratquad_dk_dpower(r, variance, power, backend: Backend = NUMPY):
    """Derivative of the rational quadratic kernel wrt ``power`` (elementwise)."""
    xp = backend.xp
    r2 = xp.square(as_f64(backend, r))
    var = as_scalar(backend, variance)
    alpha = as_scalar(backend, power)
    return -var * xp.exp(alpha * (np.log(2.0) - xp.log1p(r2 + 1.0))) * xp.log1p(r2 / 2.0)


def expquad_k_of_r(r, variance, backend: Backend = NUMPY):
    """Exponentiated quadratic (squared exponential): ``variance * exp(-r**2 / 2)``."""
    xp = backend.xp
    return as_scalar(backend, variance) * xp.exp(-0.5 * xp.square(as_f64(backend, r)))


def expquad_dk_dr(r, variance, backend: Backend = NUMPY):
    """Derivative of the exponentiated quadratic with respect to ``r``: ``-r * k(r)``."""
    return -as_f64(backend, r) * expquad_k_of_r(r, variance, backend)


def expquad_dk2_drdr(r, variance, backend: Backend = NUMPY):
    """Second derivative of the exponentiated quadratic with respect to ``r``."""
    return (backend.xp.square(as_f64(backend, r)) - 1.0) * expquad_k_of_r(r, variance, backend)
