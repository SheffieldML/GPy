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

from ...util.backend import NUMPY, Backend, as_f64
from . import inner_product_ops

FOUR_OVER_TAU = 2.0 / math.pi


# Functions of the weighted inner product ``s`` and squared norms ``p`` (rows) and
# ``q`` (columns). The bias is added to all three.


def mlp_k(s, p, q, variance, bias_variance, backend: Backend = NUMPY):
    """The covariance, shape ``(n, m)``."""
    xp = backend.xp
    b = as_f64(backend, bias_variance)
    normalised = (s + b) / xp.sqrt(p + b + 1.0)[:, None] / xp.sqrt(q + b + 1.0)[None, :]
    return as_f64(backend, variance) * FOUR_OVER_TAU * xp.arcsin(normalised)


def mlp_k_diag(p, variance, bias_variance, backend: Backend = NUMPY):
    """The diagonal of the covariance, where ``s = p = q``."""
    g = p + as_f64(backend, bias_variance)
    return as_f64(backend, variance) * FOUR_OVER_TAU * backend.xp.arcsin(g / (g + 1.0))


def mlp_dk_ds(s, p, q, variance, bias_variance, backend: Backend = NUMPY):
    """Derivative of the covariance with respect to ``s``, shape ``(n, m)``."""
    xp = backend.xp
    b = as_f64(backend, bias_variance)
    scale = as_f64(backend, variance) * FOUR_OVER_TAU
    return scale / xp.sqrt((p + b + 1.0)[:, None] * (q + b + 1.0)[None, :] - xp.square(s + b))


def mlp_second_derivatives(s, p, q, variance, bias_variance, backend: Backend = NUMPY):
    """The derivatives that ``inner_product_ops.second_gradients_X`` needs. ``s``, ``p`` and ``q`` broadcast."""
    xp = backend.xp
    b = as_f64(backend, bias_variance)
    s, p, q = s + b, p + b + 1.0, q + b + 1.0
    ds = as_f64(backend, variance) * FOUR_OVER_TAU / xp.sqrt(p * q - xp.square(s))
    cubed = ds / (p * q - xp.square(s))
    return ds, s * cubed, -0.5 * p * cubed, -0.5 * q * cubed, 0.25 * s * cubed


def mlp_contract(dL_dK, dk_ds, s, p, q, bias_variance, backend: Backend = NUMPY):
    """``C``, ``a`` and ``d`` of ``inner_product_ops``, given ``mlp_dk_ds``."""
    xp = backend.xp
    b = as_f64(backend, bias_variance)
    C = dk_ds * as_f64(backend, dL_dK)
    # dK/dp = -dK/ds (s + b) / (2 (p + b + 1)), and the same for q
    C_gram = (s + b) * C
    return C, -xp.sum(C_gram, axis=1) / (p + b + 1.0) / 2.0, -xp.sum(C_gram, axis=0) / (q + b + 1.0) / 2.0


def mlp_contract_diag(dL_dKdiag, p, variance, bias_variance, backend: Backend = NUMPY):
    """``c`` of ``inner_product_ops``."""
    xp = backend.xp
    g = p + as_f64(backend, bias_variance)
    dk = as_f64(backend, variance) * FOUR_OVER_TAU / (xp.sqrt(1.0 - xp.square(g / (g + 1.0))) * xp.square(g + 1.0))
    return dk * as_f64(backend, dL_dKdiag)


# Functions of the inputs.


def _products(X, X2, w, backend):
    s = inner_product_ops.inner_product(X, X2, w, backend=backend)
    p = inner_product_ops.squared_norm(X, w, backend=backend)
    return s, p, p if X2 is None else inner_product_ops.squared_norm(X2, w, backend=backend)


def mlp_K(X, variance, weight_variance, bias_variance, X2=None, backend: Backend = NUMPY):
    """MLP Gram matrix, shape ``(n, m)``."""
    return mlp_k(*_products(X, X2, weight_variance, backend), variance, bias_variance, backend=backend)


def mlp_kdiag(X, variance, weight_variance, bias_variance, backend: Backend = NUMPY):
    """Diagonal of the MLP Gram matrix, shape ``(n,)``."""
    p = inner_product_ops.squared_norm(X, weight_variance, backend=backend)
    return mlp_k_diag(p, variance, bias_variance, backend=backend)


def mlp_gradients(dL_dK, X, X2, variance, weight_variance, bias_variance, ARD=False, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dK * K)`` for full matrices.

    Returns ``(d_variance, d_weight_variance, d_bias_variance, dX, dX2)``.
    When ``X2`` is ``None``, ``dX2`` equals ``dX``.
    """
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    w = as_f64(backend, weight_variance)
    products = _products(X, X2, w, backend)
    K = mlp_k(*products, variance, bias_variance, backend=backend)
    dk_ds = mlp_dk_ds(*products, variance, bias_variance, backend=backend)
    C, a, d = mlp_contract(dL_dK, dk_ds, *products, bias_variance, backend=backend)
    dvar = xp.sum(dL_dK * K) / as_f64(backend, variance)
    dw = inner_product_ops.gradients_weights(C, X, X2, a, d, ARD=ARD, backend=backend)
    db = xp.sum(C) + xp.sum(a) + xp.sum(d)
    dX = inner_product_ops.gradients_X(C, X, X2, w, a, d, backend=backend)
    dX2 = dX if X2 is None else inner_product_ops.gradients_X(C.T, X2, X, w, d, a, backend=backend)
    return dvar, dw, db, dX, dX2


def mlp_gradients_diag(dL_dKdiag, X, variance, weight_variance, bias_variance, ARD=False, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dKdiag * Kdiag)``.

    Returns ``(d_variance, d_weight_variance, d_bias_variance, dX)``.
    """
    xp = backend.xp
    dL_dKdiag = as_f64(backend, dL_dKdiag)
    p = inner_product_ops.squared_norm(X, weight_variance, backend=backend)
    dvar = xp.sum(dL_dKdiag * mlp_k_diag(p, variance, bias_variance, backend=backend)) / as_f64(backend, variance)
    c = mlp_contract_diag(dL_dKdiag, p, variance, bias_variance, backend=backend)
    dw = inner_product_ops.gradients_weights_diag(c, X, ARD=ARD, backend=backend)
    return dvar, dw, xp.sum(c), inner_product_ops.gradients_X_diag(c, X, weight_variance, backend=backend)
