"""Pure NumPy primitives for the multi-layer perceptron kernel (CIP-0016 Phase 3).

The kernel is ``variance * (2/pi) * arcsin(x'Wy + b) / sqrt(...)`` with weight
variance ``W`` and bias variance ``b``. Gradients use the same algebra as the
class implementation. The ARD and isotropic weight cases share one
normalisation helper. Diagonal and full-matrix forms are separate functions.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
Parameters may be arrays of shape ``(1,)`` or, for ARD, ``(input_dim,)``.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

from ...util.backend import NUMPY, Backend, as_f64

FOUR_OVER_TAU = 2.0 / math.pi


class MLPPartials(NamedTuple):
    """What the full-matrix gradients need besides ``dL_dK`` (see ``mlp_partials``)."""

    dK_dgram: Any  # (n, m), derivative of K with respect to the unnormalised Gram matrix
    gram: Any  # (n, m)
    X_prod: Any  # (n,)
    X2_prod: Any  # (m,)


def _row_prod(X, w, b, xp):
    """``sum_q w_q x_{iq}^2 + b`` for each row ``i``."""
    return xp.sum(xp.square(X) * w, axis=1) + b


def _gram(X, X2, w, b, xp):
    """``X diag(w) X2' + b``, the unnormalised Gram matrix."""
    return xp.dot(X * w, X2.T) + b


def mlp_K(X, variance, weight_variance, bias_variance, X2=None, backend: Backend = NUMPY):
    """MLP Gram matrix, shape ``(n, m)``."""
    xp = backend.xp
    X = as_f64(backend, X)
    var = as_f64(backend, variance)
    w = as_f64(backend, weight_variance)
    b = as_f64(backend, bias_variance)
    X2 = X if X2 is None else as_f64(backend, X2)
    X_denom = xp.sqrt(_row_prod(X, w, b, xp) + 1.0)
    X2_denom = xp.sqrt(_row_prod(X2, w, b, xp) + 1.0)
    normalised = _gram(X, X2, w, b, xp) / X_denom[:, None] / X2_denom[None, :]
    return var * FOUR_OVER_TAU * xp.arcsin(normalised)


def mlp_kdiag(X, variance, weight_variance, bias_variance, backend: Backend = NUMPY):
    """Diagonal of the MLP Gram matrix, shape ``(n,)``."""
    xp = backend.xp
    X = as_f64(backend, X)
    var = as_f64(backend, variance)
    w = as_f64(backend, weight_variance)
    b = as_f64(backend, bias_variance)
    X_prod = _row_prod(X, w, b, xp)
    return var * FOUR_OVER_TAU * xp.arcsin(X_prod / (X_prod + 1.0))


def mlp_partials(X, X2, variance, weight_variance, bias_variance, backend: Backend = NUMPY):
    """The parts of the gradients that do not depend on ``dL_dK``, so that they can be cached.

    Returns an ``MLPPartials``. When ``X2`` is ``None``, ``X2_prod`` equals ``X_prod``.
    """
    xp = backend.xp
    X = as_f64(backend, X)
    var = as_f64(backend, variance)
    w = as_f64(backend, weight_variance)
    b = as_f64(backend, bias_variance)
    X_prod = _row_prod(X, w, b, xp)
    if X2 is None:
        X2, X2_prod = X, X_prod
    else:
        X2 = as_f64(backend, X2)
        X2_prod = _row_prod(X2, w, b, xp)
    gram = _gram(X, X2, w, b, xp)
    dK_dgram = var * FOUR_OVER_TAU / xp.sqrt((X_prod[:, None] + 1.0) * (X2_prod[None, :] + 1.0) - xp.square(gram))
    return MLPPartials(dK_dgram, gram, X_prod, X2_prod)


def mlp_gradients_params(
    dL_dK, X, X2, K, partials, variance, weight_variance, bias_variance, ARD=False, backend: Backend = NUMPY
):
    """Gradients of ``sum(dL_dK * K)`` with respect to the parameters.

    ``partials`` comes from ``mlp_partials`` for the same inputs and parameters.
    Returns ``(d_variance, d_weight_variance, d_bias_variance)``.
    """
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    X = as_f64(backend, X)
    X2 = X if X2 is None else as_f64(backend, X2)
    var = as_f64(backend, variance)
    w = as_f64(backend, weight_variance)
    b = as_f64(backend, bias_variance)
    dK_dgram, gram, X_prod, X2_prod = partials

    dvar = xp.sum(dL_dK * K) / var
    common = dK_dgram * dL_dK
    common_gram = common * gram
    rows = xp.sum(common_gram, axis=1) / (X_prod + 1.0)
    cols = xp.sum(common_gram, axis=0) / (X2_prod + 1.0)
    if ARD:
        # sum_nm common_nm X_nq X2_mq, without an (n, m, q) array
        dw_pair = xp.sum(xp.dot(common, X2) * X, axis=0)
        dw = dw_pair - (xp.dot(rows, xp.square(X)) + xp.dot(cols, xp.square(X2))) / 2.0
    else:
        dw = (xp.sum(common * (gram - b)) - (xp.dot(rows, X_prod - b) + xp.dot(cols, X2_prod - b)) / 2.0) / w
    db = xp.sum(common) - (xp.sum(rows) + xp.sum(cols)) / 2.0
    return dvar, dw, db


def mlp_gradients_X(dL_dK, X, X2, partials, weight_variance, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dK * K)`` with respect to the inputs, ``(dX, dX2)``.

    When ``X2`` is ``None``, ``dX2`` equals ``dX``, and ``dL_dK`` is symmetrised
    before the gradient is formed (as in the class implementation).
    """
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    X = as_f64(backend, X)
    w = as_f64(backend, weight_variance)
    dK_dgram, gram, X_prod, X2_prod = partials
    common = dK_dgram * dL_dK
    if X2 is None:
        common = common + common.T
        dX = xp.dot(common, X) * w - (xp.sum(common * gram, axis=1) / (X_prod + 1.0))[:, None] * X * w
        return dX, dX
    X2 = as_f64(backend, X2)
    common_gram = common * gram
    dX = xp.dot(common, X2) * w - (xp.sum(common_gram, axis=1) / (X_prod + 1.0))[:, None] * X * w
    dX2 = xp.dot(common.T, X) * w - (xp.sum(common_gram, axis=0) / (X2_prod + 1.0))[:, None] * X2 * w
    return dX, dX2


def mlp_gradients(dL_dK, X, X2, variance, weight_variance, bias_variance, ARD=False, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dK * K)`` for full matrices.

    Returns ``(d_variance, d_weight_variance, d_bias_variance, dX, dX2)``; see
    ``mlp_gradients_params`` and ``mlp_gradients_X``.
    """
    K = mlp_K(X, variance, weight_variance, bias_variance, X2=X2, backend=backend)
    partials = mlp_partials(X, X2, variance, weight_variance, bias_variance, backend=backend)
    params = mlp_gradients_params(
        dL_dK, X, X2, K, partials, variance, weight_variance, bias_variance, ARD=ARD, backend=backend
    )
    return params + mlp_gradients_X(dL_dK, X, X2, partials, weight_variance, backend=backend)


def mlp_gradients_diag(dL_dKdiag, X, variance, weight_variance, bias_variance, ARD=False, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dKdiag * Kdiag)``.

    Returns ``(d_variance, d_weight_variance, d_bias_variance, dX)``.
    """
    xp = backend.xp
    dL_dKdiag = as_f64(backend, dL_dKdiag)
    X = as_f64(backend, X)
    var = as_f64(backend, variance)
    w = as_f64(backend, weight_variance)
    b = as_f64(backend, bias_variance)

    K = mlp_kdiag(X, var, w, b, backend=backend)
    dvar = xp.sum(dL_dKdiag * K) / var
    X_prod = _row_prod(X, w, b, xp)
    common = var * FOUR_OVER_TAU / (xp.sqrt(1 - xp.square(X_prod / (X_prod + 1))) * xp.square(X_prod + 1)) * dL_dKdiag
    dw = xp.dot(common, xp.square(X)) if ARD else xp.sum(common * (X_prod - b)) / w
    db = xp.sum(common)
    dX = common[:, None] * X * w * 2
    return dvar, dw, db, dX
