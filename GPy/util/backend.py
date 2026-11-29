"""The thin linear-algebra layer the pure ops modules are written against (CIP-0016, rule R6).

Ops modules receive a ``Backend`` and do not import SciPy or ``GPy.util.linalg``
themselves. ``NUMPY`` binds the NumPy/SciPy stack together with GPy's numerical
policy: ``cholesky`` is ``jitchol`` (escalating jitter on failure), exactly as the
legacy inference code calls it, so existing results do not move. Other backends,
for example JAX in tests, supply the same fields with their own primitives.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import scipy.linalg

from .linalg import dpotri, dpotrs, jitchol, symmetrify


class Backend(NamedTuple):
    """Array namespace and linear-algebra primitives used by the ops modules."""

    xp: Any
    cholesky: Callable  # (A) -> L lower, with L @ L.T == A for positive definite A
    solve_triangular: Callable  # (L, B, trans=False) for lower-triangular L
    qr: Callable  # (A) -> Q, R reduced QR
    cho_solve: Callable  # (L, B) -> A^{-1} B, where A = L @ L.T with L lower
    chol_inverse: Callable  # (L) -> A^{-1}, symmetric, where A = L @ L.T with L lower


def _solve_triangular(L, B, trans=False):
    return scipy.linalg.solve_triangular(L, B, lower=True, trans=1 if trans else 0)


def _cho_solve(L, B):
    X, _ = dpotrs(L, B, lower=1)
    return X


def _chol_inverse(L):
    Ai, _ = dpotri(L, lower=1)
    symmetrify(Ai)
    return Ai


NUMPY = Backend(np, jitchol, _solve_triangular, np.linalg.qr, _cho_solve, _chol_inverse)
