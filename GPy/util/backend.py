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
from scipy.linalg import blas, lapack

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
    # (F, A) -> L lower with positive diagonal, the LQ factor of [I, F], given A = F @ F.T.
    # None: it is taken from ``qr``, which suits a backend that traces or differentiates.
    lq_identity: Callable | None = None


def _solve_triangular(L, B, trans=False):
    return scipy.linalg.solve_triangular(L, B, lower=True, trans=1 if trans else 0)


def _cho_solve(L, B):
    X, _ = dpotrs(L, B, lower=1)
    return X


def _chol_inverse(L):
    Ai, _ = dpotri(L, lower=1)
    symmetrify(Ai)
    return Ai


def _lq_identity(F, A):
    """Lower ``L`` of the LQ factorisation ``[I, F] = L @ Q``, with a positive diagonal. ``Q`` is never formed.

    CholeskyQR2 where it is as accurate as Householder QR, and Householder QR elsewhere. With
    ``W = [I, F]`` (m x k), CholeskyQR2 is backward stable when
    ``8 cond(W) sqrt(u (m k + m (m + 1))) <= 1`` for unit roundoff ``u`` (Yamamoto, Nakatsukasa,
    Yanagisawa and Fukaya, ETNA 44, 2015). Here the smallest singular value of ``W`` is at least 1,
    so ``cond(W)^2 <= trace(I + A)``, and the condition is checked without computing ``cond(W)``.
    """
    m, n = F.shape
    u = 0.5 * np.finfo(np.float64).eps
    if 64.0 * (m + np.trace(A)) * u * m * (n + 2 * m + 1) <= 1.0:  # False for NaN
        B = A.copy()
        B.flat[:: m + 1] += 1.0
        L1, info = lapack.dpotrf(B, lower=1, clean=1)
        if info == 0:
            # The rows of L1^{-1} W are orthonormal but for rounding. A second Cholesky factor corrects it.
            Li = lapack.dtrtri(L1, lower=1)[0]
            G = blas.dtrsm(1.0, L1, F, lower=1)
            L2, info = lapack.dpotrf(Li @ Li.T + G @ G.T, lower=1, clean=1)
            if info == 0:
                return L1 @ L2
    # QR of [I; F.T], using that its top block is already triangular.
    R = lapack.dtpqrt(0, min(m, 32), np.eye(m, order="F"), np.array(F.T, order="F"), overwrite_a=1, overwrite_b=1)[0]
    d = np.diagonal(R)
    return np.triu(R).T * np.where(d == 0.0, 1.0, np.sign(d))


NUMPY_SPECIAL = Special(
    scipy.special.log_ndtr,
    scipy.special.ndtr,
    partial(normal_cdf_ops.log_cdf_normal, np),
    partial(normal_cdf_ops.deriv_log_cdf_normal, np),
)

NUMPY = Backend(np, jitchol, _solve_triangular, np.linalg.qr, _cho_solve, _chol_inverse, NUMPY_SPECIAL, _lq_identity)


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
