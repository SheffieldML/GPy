"""The thin linear-algebra layer the pure ops modules are written against (CIP-0016, rule R6).

Ops modules receive a ``Backend`` and do not import SciPy or ``GPy.util.linalg``
themselves. ``NUMPY`` binds the NumPy/SciPy stack together with GPy's numerical
policy: ``cholesky`` is ``jitchol`` (escalating jitter on failure), exactly as the
legacy inference code calls it, so existing results do not move. Other backends,
for example JAX in tests, supply the same fields with their own primitives.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import numpy as np
import scipy.linalg
import scipy.special

from . import normal_cdf_ops
from .linalg import dpotri, dpotrs, jitchol, symmetrify


class Special(NamedTuple):
    """Gaussian special functions used by the Bernoulli-probit and EP ops (CIP-0016 Phase 4b).

    Each field takes the argument ``z`` alone and returns the same shape. ``log_ndtr`` and
    ``ndtr`` are the latent-space probit terms. ``log_cdf_normal`` and ``deriv_log_cdf_normal``
    are the Cody evaluations the EP moments use. They are accurate in the tails, where
    ``log_ndtr`` is not the same function.
    """

    log_ndtr: Callable  # (z) -> log Phi(z)
    ndtr: Callable  # (z) -> Phi(z)
    log_cdf_normal: Callable  # (z) -> log Phi(z), Cody helpers
    deriv_log_cdf_normal: Callable  # (z) -> phi(z) / Phi(z), Cody helpers


class Backend(NamedTuple):
    """Array namespace and linear-algebra primitives used by the ops modules."""

    xp: Any
    cholesky: Callable  # (A) -> L lower, with L @ L.T == A for positive definite A
    solve_triangular: Callable  # (L, B, trans=False) for lower-triangular L
    qr: Callable  # (A) -> Q, R reduced QR
    cho_solve: Callable  # (L, B) -> A^{-1} B, where A = L @ L.T with L lower
    chol_inverse: Callable  # (L) -> A^{-1}, symmetric, where A = L @ L.T with L lower
    special: Special  # Gaussian special functions (see ``Special``)


def _solve_triangular(L, B, trans=False):
    return scipy.linalg.solve_triangular(L, B, lower=True, trans=1 if trans else 0)


def _cho_solve(L, B):
    X, _ = dpotrs(L, B, lower=1)
    return X


def _chol_inverse(L):
    Ai, _ = dpotri(L, lower=1)
    symmetrify(Ai)
    return Ai


NUMPY_SPECIAL = Special(
    scipy.special.log_ndtr,
    scipy.special.ndtr,
    partial(normal_cdf_ops.log_cdf_normal, np),
    partial(normal_cdf_ops.deriv_log_cdf_normal, np),
)

NUMPY = Backend(np, jitchol, _solve_triangular, np.linalg.qr, _cho_solve, _chol_inverse, NUMPY_SPECIAL)


def as_f64(backend, x):
    """``x`` as a float64 array in ``backend``'s namespace.

    Traced values stay traced: never use ``np.asarray`` or ``float`` on an
    argument that may be a JAX tracer (CIP-0016 rules R3 and R4).
    """
    return backend.xp.asarray(x, dtype=backend.xp.float64)


def as_scalar(backend, x):
    """The first element of ``x`` as a 0-d float64 array in ``backend``'s namespace.

    Parameter values (variances, lengthscales, noise) arrive as one-element arrays,
    or as Python floats. Keeping the result an array lets ``jax.grad`` see through it.
    """
    xp = backend.xp
    return xp.reshape(xp.asarray(x, dtype=xp.float64), (-1,))[0]
