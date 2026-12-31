"""Pure NumPy stationary covariance-of-r primitives (CIP-000F Stage 2).

Covers Exponential / OU, Matern-3/2 and Matern-5/2. RBF lives in ``rbf_ops``.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

import numpy as np

from ...util.backend import NUMPY, Backend, as_f64, as_scalar
from . import stationary_ops

_MAX_SCALED_R = 1e8
_SQRT3 = np.sqrt(3.0)
_SQRT5 = np.sqrt(5.0)


def exponential_k_of_r(r, variance, backend: Backend = NUMPY):
    xp = backend.xp
    r = as_f64(backend, r)
    return as_scalar(backend, variance) * xp.exp(-r)


def exponential_dk_dr(r, variance, backend: Backend = NUMPY):
    return -exponential_k_of_r(r, variance, backend=backend)


def exponential_dk2_drdr(r, variance, backend: Backend = NUMPY):
    return exponential_k_of_r(r, variance, backend=backend)


def matern32_k_of_r(r, variance, backend: Backend = NUMPY):
    xp = backend.xp
    r = as_f64(backend, r)
    return as_scalar(backend, variance) * (1.0 + _SQRT3 * r) * xp.exp(-_SQRT3 * r)


def matern32_dk_dr(r, variance, backend: Backend = NUMPY):
    xp = backend.xp
    r = as_f64(backend, r)
    return -3.0 * as_scalar(backend, variance) * r * xp.exp(-_SQRT3 * r)


def matern32_dk2_drdr(r, variance, backend: Backend = NUMPY):
    xp = backend.xp
    r = as_f64(backend, r)
    return 3.0 * as_scalar(backend, variance) * (_SQRT3 * r - 1.0) * xp.exp(-_SQRT3 * r)


def matern52_k_of_r(r, variance, backend: Backend = NUMPY):
    xp = backend.xp
    r = as_f64(backend, r)
    return as_scalar(backend, variance) * (1.0 + _SQRT5 * r + 5.0 / 3.0 * r**2) * xp.exp(-_SQRT5 * r)


def matern52_dk_dr(r, variance, backend: Backend = NUMPY):
    xp = backend.xp
    r = as_f64(backend, r)
    v = as_scalar(backend, variance)
    return v * (10.0 / 3.0 * r - 5.0 * r - 5.0 * _SQRT5 / 3.0 * r**2) * xp.exp(-_SQRT5 * r)


def matern52_dk2_drdr(r, variance, backend: Backend = NUMPY):
    xp = backend.xp
    r = as_f64(backend, r)
    return 5.0 / 3.0 * as_scalar(backend, variance) * (5.0 * r**2 - _SQRT5 * r - 1.0) * xp.exp(-_SQRT5 * r)


def K_exponential(X, variance, lengthscale, X2=None, ARD=False, max_scaled_r=_MAX_SCALED_R, backend: Backend = NUMPY):
    r = stationary_ops.scaled_dist(X, lengthscale, X2=X2, ARD=ARD, max_scaled_r=max_scaled_r, backend=backend)
    return exponential_k_of_r(r, variance, backend=backend)


def K_matern32(X, variance, lengthscale, X2=None, ARD=False, max_scaled_r=_MAX_SCALED_R, backend: Backend = NUMPY):
    r = stationary_ops.scaled_dist(X, lengthscale, X2=X2, ARD=ARD, max_scaled_r=max_scaled_r, backend=backend)
    return matern32_k_of_r(r, variance, backend=backend)


def K_matern52(X, variance, lengthscale, X2=None, ARD=False, max_scaled_r=_MAX_SCALED_R, backend: Backend = NUMPY):
    r = stationary_ops.scaled_dist(X, lengthscale, X2=X2, ARD=ARD, max_scaled_r=max_scaled_r, backend=backend)
    return matern52_k_of_r(r, variance, backend=backend)
