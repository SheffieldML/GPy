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
from . import inner_product_ops

FOUR_OVER_TAU = 2.0 / math.pi


class MLPPartials(NamedTuple):
    """What the full-matrix gradients need besides ``dL_dK`` (see ``mlp_partials``)."""

    dK_dgram: Any  # (n, m), derivative of K with respect to the unnormalised Gram matrix
    gram: Any  # (n, m)
    X_prod: Any  # (n,)
    X2_prod: Any  # (m,)


def mlp_K(X, variance, weight_variance, bias_variance, X2=None, backend: Backend = NUMPY):
    """MLP Gram matrix, shape ``(n, m)``."""
    xp = backend.xp
    X = as_f64(backend, X)
    var = as_f64(backend, variance)
    w = as_f64(backend, weight_variance)
    b = as_f64(backend, bias_variance)
    X_denom = xp.sqrt(inner_product_ops.squared_norm(X, w, backend=backend) + b + 1.0)
    X2_denom = X_denom if X2 is None else xp.sqrt(inner_product_ops.squared_norm(X2, w, backend=backend) + b + 1.0)
    normalised = (inner_product_ops.inner_product(X, X2, w, backend=backend) + b) / X_denom[:, None] / X2_denom[None, :]
    return var * FOUR_OVER_TAU * xp.arcsin(normalised)


def mlp_kdiag(X, variance, weight_variance, bias_variance, backend: Backend = NUMPY):
    """Diagonal of the MLP Gram matrix, shape ``(n,)``."""
    xp = backend.xp
    X = as_f64(backend, X)
    var = as_f64(backend, variance)
    w = as_f64(backend, weight_variance)
    b = as_f64(backend, bias_variance)
    X_prod = inner_product_ops.squared_norm(X, w, backend=backend) + b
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
    X_prod = inner_product_ops.squared_norm(X, w, backend=backend) + b
    X2_prod = X_prod if X2 is None else inner_product_ops.squared_norm(X2, w, backend=backend) + b
    gram = inner_product_ops.inner_product(X, X2, w, backend=backend) + b
    dK_dgram = var * FOUR_OVER_TAU / xp.sqrt((X_prod[:, None] + 1.0) * (X2_prod[None, :] + 1.0) - xp.square(gram))
    return MLPPartials(dK_dgram, gram, X_prod, X2_prod)


def _weighted_partials(dL_dK, partials, backend):
    """``C``, ``a`` and ``d`` of ``inner_product_ops`` for the MLP covariance."""
    xp = backend.xp
    C = partials.dK_dgram * dL_dK
    C_gram = C * partials.gram
    a = -xp.sum(C_gram, axis=1) / (partials.X_prod + 1.0) / 2.0
    d = -xp.sum(C_gram, axis=0) / (partials.X2_prod + 1.0) / 2.0
    return C, a, d


def mlp_gradients_params(dL_dK, X, X2, K, partials, variance, ARD=False, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dK * K)`` with respect to the parameters.

    ``partials`` comes from ``mlp_partials`` for the same inputs and parameters.
    Returns ``(d_variance, d_weight_variance, d_bias_variance)``.
    """
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    dvar = xp.sum(dL_dK * K) / as_f64(backend, variance)
    C, a, d = _weighted_partials(dL_dK, partials, backend)
    dw = inner_product_ops.gradients_weights(C, X, X2, a, d, ARD=ARD, backend=backend)
    # The bias is added to the inner product and to both norms.
    return dvar, dw, xp.sum(C) + xp.sum(a) + xp.sum(d)


def mlp_gradients_X(dL_dK, X, X2, partials, weight_variance, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dK * K)`` with respect to the inputs, ``(dX, dX2)``.

    When ``X2`` is ``None``, ``dX2`` equals ``dX``, and ``dL_dK`` is symmetrised
    before the gradient is formed (as in the class implementation).
    """
    C, a, d = _weighted_partials(as_f64(backend, dL_dK), partials, backend)
    dX = inner_product_ops.gradients_X(C, X, X2, weight_variance, a, d, backend=backend)
    if X2 is None:
        return dX, dX
    return dX, inner_product_ops.gradients_X(C.T, X2, X, weight_variance, d, a, backend=backend)


def mlp_gradients(dL_dK, X, X2, variance, weight_variance, bias_variance, ARD=False, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dK * K)`` for full matrices.

    Returns ``(d_variance, d_weight_variance, d_bias_variance, dX, dX2)``; see
    ``mlp_gradients_params`` and ``mlp_gradients_X``.
    """
    K = mlp_K(X, variance, weight_variance, bias_variance, X2=X2, backend=backend)
    partials = mlp_partials(X, X2, variance, weight_variance, bias_variance, backend=backend)
    params = mlp_gradients_params(dL_dK, X, X2, K, partials, variance, ARD=ARD, backend=backend)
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
    X_prod = inner_product_ops.squared_norm(X, w, backend=backend) + b
    common = var * FOUR_OVER_TAU / (xp.sqrt(1 - xp.square(X_prod / (X_prod + 1))) * xp.square(X_prod + 1)) * dL_dKdiag
    dw = inner_product_ops.gradients_weights_diag(common, X, ARD=ARD, backend=backend)
    return dvar, dw, xp.sum(common), inner_product_ops.gradients_X_diag(common, X, w, backend=backend)
