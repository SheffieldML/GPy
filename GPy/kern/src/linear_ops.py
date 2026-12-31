"""Pure NumPy primitives for the Linear and Poly kernels (CIP-0016 Phase 3).

``Linear``: ``k(x, y) = sum_i variance_i x_i y_i`` (one variance, or one per
dimension when ``ARD``). ``Poly``: ``k(x, y) = variance * (scale x.y + bias)^order``.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

from ...util.backend import NUMPY, Backend, as_f64, as_scalar
from . import inner_product_ops

# --------------------------------------------------------------------- Linear


def linear_K(X, variances, X2=None, ARD=False, backend: Backend = NUMPY):
    """Linear Gram matrix, shape ``(n, m)``."""
    return inner_product_ops.inner_product(X, X2, variances, backend=backend)


def linear_kdiag(X, variances, backend: Backend = NUMPY):
    """Diagonal of the linear Gram matrix: ``sum_i variance_i x_i^2`` for each row."""
    return inner_product_ops.squared_norm(X, variances, backend=backend)


def linear_gradients_params(dL_dK, X, X2, variances, ARD=False, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``variances``.

    Returns an array of shape ``(input_dim,)`` when ``ARD``, otherwise a scalar.
    """
    return inner_product_ops.gradients_weights(as_f64(backend, dL_dK), X, X2, ARD=ARD, backend=backend)


def linear_gradients_X(dL_dK, X, X2, variances, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``X``, shape ``(n, d)``."""
    return inner_product_ops.gradients_X(as_f64(backend, dL_dK), X, X2, variances, backend=backend)


# ----------------------------------------------------------------------- Poly


def poly_k(s, variance, bias, order, backend: Backend = NUMPY):
    """The covariance as a function of the scaled dot product ``s``."""
    return (s + as_scalar(backend, bias)) ** order * as_scalar(backend, variance)


def poly_dk_ds(s, variance, bias, order, backend: Backend = NUMPY):
    """Derivative of the covariance with respect to the scaled dot product ``s``."""
    return (s + as_scalar(backend, bias)) ** (order - 1.0) * (as_scalar(backend, variance) * order)


def poly_d2k_ds2(s, variance, bias, order, backend: Backend = NUMPY):
    """Second derivative of the covariance with respect to the scaled dot product ``s``."""
    if order == 1:
        return backend.xp.zeros_like(s)
    return (s + as_scalar(backend, bias)) ** (order - 2.0) * (as_scalar(backend, variance) * order * (order - 1.0))


def poly_K(X, variance, scale, bias, order, X2=None, backend: Backend = NUMPY):
    """Polynomial Gram matrix, shape ``(n, m)``."""
    s = inner_product_ops.inner_product(X, X2, scale, backend=backend)
    return poly_k(s, variance, bias, order, backend=backend)


def poly_kdiag(X, variance, scale, bias, order, backend: Backend = NUMPY):
    """Diagonal of the polynomial Gram matrix, computed row by row (no ``n x n`` matrix)."""
    p = inner_product_ops.squared_norm(X, scale, backend=backend)
    return poly_k(p, variance, bias, order, backend=backend)


def poly_gradients_params(dL_dK, X, X2, variance, scale, bias, order, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dK * K)`` with respect to ``(variance, scale, bias)``.

    Returns ``(d_variance, d_scale, d_bias)``, all scalars.
    """
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    s = inner_product_ops.inner_product(X, X2, scale, backend=backend)
    C = dL_dK * poly_dk_ds(s, variance, bias, order, backend=backend)
    d_variance = xp.sum(dL_dK * (s + as_scalar(backend, bias)) ** order)
    return d_variance, inner_product_ops.gradients_weights(C, X, X2, backend=backend), xp.sum(C)


def poly_gradients_params_diag(dL_dKdiag, X, variance, scale, bias, order, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dKdiag * Kdiag)`` with respect to ``(variance, scale, bias)``, all scalars."""
    xp = backend.xp
    dL_dKdiag = as_f64(backend, dL_dKdiag)
    p = inner_product_ops.squared_norm(X, scale, backend=backend)
    c = dL_dKdiag * poly_dk_ds(p, variance, bias, order, backend=backend)
    d_variance = xp.sum(dL_dKdiag * (p + as_scalar(backend, bias)) ** order)
    return d_variance, inner_product_ops.gradients_weights_diag(c, X, backend=backend), xp.sum(c)


def poly_gradients_X(dL_dK, X, X2, variance, scale, bias, order, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``X``, shape ``(n, d)``.

    When ``X2`` is ``None``, ``X`` is both inputs of ``K``, and both contribute.
    """
    s = inner_product_ops.inner_product(X, X2, scale, backend=backend)
    C = as_f64(backend, dL_dK) * poly_dk_ds(s, variance, bias, order, backend=backend)
    return inner_product_ops.gradients_X(C, X, X2, scale, backend=backend)


def poly_gradients_X_diag(dL_dKdiag, X, variance, scale, bias, order, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dKdiag * Kdiag)`` with respect to ``X``, shape ``(n, d)``."""
    p = inner_product_ops.squared_norm(X, scale, backend=backend)
    c = as_f64(backend, dL_dKdiag) * poly_dk_ds(p, variance, bias, order, backend=backend)
    return inner_product_ops.gradients_X_diag(c, X, scale, backend=backend)
