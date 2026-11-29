"""Pure NumPy RBF / squared-exponential primitives (CIP-000F Stage 2).

Array-in / array-out helpers with no ``Kern`` / ``paramz`` coupling. Wrappers
on ``GPy.kern.RBF`` unwrap parameter values once and delegate here.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

import numpy as np

from ...util.backend import NUMPY, Backend, as_f64, as_scalar
from . import stationary_ops

# Match ``Stationary._MAX_SCALED_R`` / RBF overflow clip used in ``K_of_r``.
_MAX_SCALED_R = 1e8
_R2_EXP_CLIP = 746.0


def k_of_r(r, variance, backend: Backend = NUMPY):
    """RBF covariance from scaled distances: ``variance * exp(-0.5 r^2)``."""
    xp = backend.xp
    r = as_f64(backend, r)
    variance = as_scalar(backend, variance)
    with np.errstate(over="ignore", invalid="ignore"):
        r2 = xp.square(r)
    r2 = xp.minimum(xp.nan_to_num(r2, nan=np.inf, posinf=np.inf), _R2_EXP_CLIP)
    return variance * xp.exp(-0.5 * r2)


def dk_dr(r, variance, backend: Backend = NUMPY):
    """First derivative of the RBF covariance wrt scaled distance ``r``."""
    r = as_f64(backend, r)
    return -r * k_of_r(r, variance, backend=backend)


def dk2_drdr(r, variance, backend: Backend = NUMPY):
    """Second derivative of the RBF covariance wrt scaled distance ``r``."""
    r = as_f64(backend, r)
    return (r**2 - 1.0) * k_of_r(r, variance, backend=backend)


def kdiag(n, variance, backend: Backend = NUMPY):
    """Diagonal of an RBF (or any stationary) Gram matrix: constant variance."""
    xp = backend.xp
    n = int(n)
    return xp.full(n, as_scalar(backend, variance), dtype=xp.float64)


def K(X, variance, lengthscale, X2=None, ARD=False, max_scaled_r=_MAX_SCALED_R, backend: Backend = NUMPY):
    """Full RBF Gram matrix from plain arrays (no ``Param`` objects)."""
    r = stationary_ops.scaled_dist(X, lengthscale, X2=X2, ARD=ARD, max_scaled_r=max_scaled_r, backend=backend)
    return k_of_r(r, variance, backend=backend)
