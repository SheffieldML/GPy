"""Pure NumPy primitives for the Linear and Poly kernels (CIP-0016 Phase 3).

``Linear``: ``k(x, y) = sum_i variance_i x_i y_i`` (one variance, or one per
dimension when ``ARD``). ``Poly``: ``k(x, y) = variance * (scale x.y + bias)^order``.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

from ...util.backend import NUMPY, Backend, as_f64, as_scalar


def _pair(X, X2, backend):
    X = as_f64(backend, X)
    X2 = X if X2 is None else as_f64(backend, X2)
    return X, X2


# --------------------------------------------------------------------- Linear


def linear_K(X, variances, X2=None, ARD=False, backend: Backend = NUMPY):
    """Linear Gram matrix, shape ``(n, m)``."""
    xp = backend.xp
    X, X2 = _pair(X, X2, backend)
    v = as_f64(backend, variances)
    if ARD:
        rv = xp.sqrt(v)
        return xp.dot(X * rv, (X2 * rv).T)
    return xp.dot(X, X2.T) * as_scalar(backend, v)


def linear_kdiag(X, variances, backend: Backend = NUMPY):
    """Diagonal of the linear Gram matrix: ``sum_i variance_i x_i^2`` for each row."""
    xp = backend.xp
    X = as_f64(backend, X)
    return xp.sum(as_f64(backend, variances) * xp.square(X), -1)


def linear_gradients_params(dL_dK, X, X2, variances, ARD=False, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``variances``.

    Returns an array of shape ``(input_dim,)`` when ``ARD``, otherwise a scalar.
    """
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    symmetric = X2 is None
    X, X2 = _pair(X, X2, backend)
    if symmetric:
        dL_dK = (dL_dK + dL_dK.T) / 2
    if ARD:
        return xp.sum(xp.dot(dL_dK, X2) * X, axis=0)
    return xp.sum(xp.dot(X, X2.T) * dL_dK)


def linear_gradients_X(dL_dK, X, X2, variances, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``X``, shape ``(n, d)``."""
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    v = as_f64(backend, variances)
    X = as_f64(backend, X)
    if X2 is None:
        dL_dK = (dL_dK + dL_dK.T) / 2
        return xp.dot(dL_dK, X) * (2 * v)
    return xp.dot(dL_dK, as_f64(backend, X2)) * v


# ----------------------------------------------------------------------- Poly


def poly_K(X, variance, scale, bias, order, X2=None, backend: Backend = NUMPY):
    """Polynomial Gram matrix, shape ``(n, m)``."""
    _, _, B = _poly_AB(X, scale, bias, order, X2=X2, backend=backend)
    return B * as_scalar(backend, variance)


def _poly_AB(X, scale, bias, order, X2=None, backend: Backend = NUMPY):
    """Dot products ``X X2^T``, the affine term ``A = scale * dot + bias`` and ``B = A^order``."""
    X, X2 = _pair(X, X2, backend)
    dot_prod = backend.xp.dot(X, X2.T)
    A = as_scalar(backend, scale) * dot_prod + as_scalar(backend, bias)
    B = A**order
    return dot_prod, A, B


def poly_kdiag(X, variance, scale, bias, order, backend: Backend = NUMPY):
    """Diagonal of the polynomial Gram matrix, computed row by row (no ``n x n`` matrix)."""
    xp = backend.xp
    X = as_f64(backend, X)
    sq = xp.sum(xp.square(X), axis=1)
    A = as_scalar(backend, scale) * sq + as_scalar(backend, bias)
    return as_scalar(backend, variance) * A**order


def poly_gradients_params(dL_dK, X, X2, variance, scale, bias, order, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dK * K)`` with respect to ``(variance, scale, bias)``.

    Returns ``(d_variance, d_scale, d_bias)``, all scalars.
    """
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    var = as_scalar(backend, variance)
    dot_prod, A, B = _poly_AB(X, scale, bias, order, X2=X2, backend=backend)
    dK_dA = var * order * A ** (order - 1.0)
    dL_dA = dL_dK * dK_dA
    d_scale = xp.sum(dL_dA * dot_prod)
    d_bias = xp.sum(dL_dA)
    d_variance = xp.sum(dL_dK * B)
    return d_variance, d_scale, d_bias


def poly_gradients_params_diag(dL_dKdiag, X, variance, scale, bias, order, backend: Backend = NUMPY):
    """Gradients of ``sum(dL_dKdiag * Kdiag)`` with respect to ``(variance, scale, bias)``, all scalars."""
    xp = backend.xp
    dL_dKdiag = as_f64(backend, dL_dKdiag)
    X = as_f64(backend, X)
    sq = xp.sum(xp.square(X), axis=1)
    A = as_scalar(backend, scale) * sq + as_scalar(backend, bias)
    dL_dA = dL_dKdiag * as_scalar(backend, variance) * order * A ** (order - 1.0)
    return xp.sum(dL_dKdiag * A**order), xp.sum(dL_dA * sq), xp.sum(dL_dA)


def poly_gradients_X(dL_dK, X, X2, variance, scale, bias, order, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``X``, shape ``(n, d)``.

    When ``X2`` is ``None``, ``X`` is both inputs of ``K``, and both contribute.
    """
    xp = backend.xp
    scale = as_scalar(backend, scale)
    _, A, _ = _poly_AB(X, scale, bias, order, X2=X2, backend=backend)
    dL_ddot = as_f64(backend, dL_dK) * as_scalar(backend, variance) * scale * order * A ** (order - 1.0)
    if X2 is None:
        return xp.dot(dL_ddot + dL_ddot.T, as_f64(backend, X))
    return xp.dot(dL_ddot, as_f64(backend, X2))


def poly_gradients_X_diag(dL_dKdiag, X, variance, scale, bias, order, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dKdiag * Kdiag)`` with respect to ``X``, shape ``(n, d)``."""
    xp = backend.xp
    X = as_f64(backend, X)
    scale = as_scalar(backend, scale)
    A = scale * xp.sum(xp.square(X), axis=1) + as_scalar(backend, bias)
    dL_dA = as_f64(backend, dL_dKdiag) * as_scalar(backend, variance) * order * A ** (order - 1.0)
    return 2.0 * scale * dL_dA[:, None] * X
