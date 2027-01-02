"""Pure NumPy/BLAS primitives for stationary kernel derivatives (CIP-000E).

These are array-in / array-out helpers with no ``Kern`` / ``paramz`` coupling.
They implement the CIP-cited winning forms (not the slow per-dimension Python
loops used as historical fallbacks).

Every function takes a ``backend`` (CIP-0016 rule R6). The default is NumPy,
so existing callers are unchanged. Passing the JAX backend traces the same
arithmetic.

Numerical note
---------------
The expanded identities ``(x-y)^2 = x^2+y^2-2xy`` and
    10|``Σ tmp·(x-y) = X·rowsum - tmp@X2`` lose precision when ``X`` and ``X2`` share
a large common offset (e.g. Unix timestamps). Cython takes the difference
first and does not suffer this. We subtract a shared column mean before the
expanded forms; that is translation-invariant for both identities and restores
accuracy when the offset is shared.
"""

from __future__ import annotations

import numpy as np

from ...util.backend import NUMPY, Backend, as_f64


def _center_pair(X, X2):
    """Subtract a shared column mean so expanded (x−y) forms stay accurate."""
    c = X.mean(axis=0)
    return X - c, X2 - c


def _check_2d(tmp, X, X2):
    """Static shape checks (shapes are known at trace time; values are not inspected)."""
    if tmp.ndim != 2 or X.ndim != 2 or X2.ndim != 2:
        raise ValueError("tmp, X, X2 must be 2-D")
    if tmp.shape[0] != X.shape[0] or tmp.shape[1] != X2.shape[0] or X.shape[1] != X2.shape[1]:
        raise ValueError("incompatible shapes for tmp, X, X2")


def lengthscale_grads_sqdiff(tmp, X, X2, backend: Backend = NUMPY):
    """Sum ``tmp[n,m] * (X[n,q] - X2[m,q])**2`` for each input dimension ``q``.
    20|
    CIP-000E form (one matmul + reductions), after shared mean-centring::

        row = tmp.sum(1); col = tmp.sum(0)
        (X**2).T @ row + (X2**2).T @ col - 2 * (X * (tmp @ X2)).sum(0)

    Parameters
    ----------
    tmp : array_like, shape (N, M)
        Weights (typically ``dK_dr * dL_dK / r``-style factors already formed
        by the kernel wrapper).
    30|    X : array_like, shape (N, Q)
    X2 : array_like, shape (M, Q)
    backend : Backend
        Array namespace and linear-algebra primitives (default NumPy).

    Returns
    -------
    grads : array, shape (Q,)
        Per-dimension squared-difference reductions (before ``/ lengthscale**3``
        scaling applied by the kernel wrapper).
    """
    xp = backend.xp
    tmp = as_f64(backend, tmp)
    X = as_f64(backend, X)
    X2 = as_f64(backend, X2)
    _check_2d(tmp, X, X2)
    X, X2 = _center_pair(X, X2)
    row = xp.sum(tmp, axis=1)
    col = xp.sum(tmp, axis=0)
    return (X * X).T @ row + (X2 * X2).T @ col - 2.0 * xp.sum(X * (tmp @ X2), axis=0)


def gradients_X_from_tmp(tmp, X, X2, backend: Backend = NUMPY):
    """Sum ``tmp[n,m] * (X[n,q] - X2[m,q])`` over ``m`` for each ``n,q``.

    CIP-000E GEMM form, after shared mean-centring::

        X * tmp.sum(1)[:, None] - tmp @ X2

    Parameters
    ----------
    tmp : array_like, shape (N, M)
        Pre-multiplied ``inv_dist * dK_dr * dL_dK`` (and symmetrised when
        ``X2 is X``), as formed by the kernel wrapper.
    X : array_like, shape (N, Q)
    X2 : array_like, shape (M, Q)
    backend : Backend
        Array namespace and linear-algebra primitives (default NumPy).

    Returns
    -------
    grad : array, shape (N, Q)
        Unscaled input gradients (wrapper divides by ``lengthscale**2``).
    """
    xp = backend.xp
    tmp = as_f64(backend, tmp)
    X = as_f64(backend, X)
    X2 = as_f64(backend, X2)
    _check_2d(tmp, X, X2)
    X, X2 = _center_pair(X, X2)
    return X * xp.sum(tmp, axis=1)[:, None] - tmp @ X2


def _safe_sqrt(r2, xp):
    """``sqrt(r2)`` with a finite derivative at ``r2 == 0``.

    The derivative of ``sqrt`` at zero is infinite. A plain ``where(r2 == 0, 0,
    sqrt(r2))`` still gives NaN under ``jax.grad``: the untaken branch's
    derivative is multiplied by zero, and ``0 * inf`` is NaN. The inner
    ``where`` keeps the square root's argument away from zero, so the untaken
    branch stays finite. NumPy does not differentiate, so it takes the root directly,
    with the same result.
    """
    if xp is np:
        return np.sqrt(np.maximum(r2, 0.0))
    zero = r2 <= 0.0
    return xp.where(zero, 0.0, xp.sqrt(xp.where(zero, 1.0, r2)))


def unscaled_dist(X, X2=None, backend: Backend = NUMPY):
    """Euclidean distances between rows of ``X`` and ``X2`` (CIP-000F Stage 2).

    Direct differences keep translation invariance under large shared offsets
    and give exact ``r=0`` for coincident points.
    """
    xp = backend.xp
    X = as_f64(backend, X)
    if X2 is None:
        X2 = X
        r2 = xp.sum((X[:, None, :] - X2[None, :, :]) ** 2, axis=-1)
        r2 = xp.where(xp.eye(r2.shape[0], dtype=bool), 0.0, r2)
        return _safe_sqrt(r2, xp)
    X2 = as_f64(backend, X2)
    r2 = xp.sum((X[:, None, :] - X2[None, :, :]) ** 2, axis=-1)
    return _safe_sqrt(r2, xp)


def scaled_dist(X, lengthscale, X2=None, ARD=False, max_scaled_r=1e8, backend: Backend = NUMPY):
    """Lengthscale-scaled distances used by stationary kernels."""
    xp = backend.xp
    X = as_f64(backend, X)
    lengthscale = as_f64(backend, lengthscale)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if ARD:
            X_sc = X / lengthscale
            X2_sc = None if X2 is None else as_f64(backend, X2) / lengthscale
            r = unscaled_dist(X_sc, X2_sc, backend=backend)
        else:
            r = unscaled_dist(X, X2, backend=backend) / lengthscale
    r = xp.nan_to_num(r, nan=np.inf, posinf=np.inf, neginf=np.inf)
    return xp.minimum(r, max_scaled_r)
