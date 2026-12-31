"""Pure functions shared by the kernels that depend on an inner product (CIP-0021).

Such a kernel depends on its inputs only through ``s = x' W y`` and, for some, the
squared norms ``p = x' W x`` and ``q = y' W y``, with ``W = diag(weights)``. The weights
are not negative, and a single one is shared by all the input dimensions.

For the gradients of ``sum(dL_dK * K)`` the kernel supplies its derivatives with
respect to these, already multiplied by ``dL_dK``:

- ``C``, shape ``(n, m)``: ``dL_dK * dK/ds``
- ``a``, shape ``(n,)``: ``sum_j dL_dK * dK/dp``; ``None`` if ``K`` does not use ``p`` and ``q``
- ``d``, shape ``(m,)``: ``sum_i dL_dK * dK/dq``; ``None`` likewise

The functions here turn them into gradients for the weights and the inputs, without
arrays larger than ``(n, m)`` or ``(n, input_dim)``. ``X2=None`` means that ``X`` is
both inputs of ``K``, and both then contribute to the gradient for ``X``.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

from ...util.backend import NUMPY, Backend, as_f64, as_scalar


def inner_product(X, X2, weights, backend: Backend = NUMPY):
    """``X W X2'``, shape ``(n, m)``. Exactly symmetric when ``X2`` is ``None``."""
    xp = backend.xp
    X = as_f64(backend, X)
    w = as_f64(backend, weights)
    if w.size == 1:
        # This order lets NumPy scale the product in place.
        return xp.dot(X, (X if X2 is None else as_f64(backend, X2)).T) * as_scalar(backend, w)
    root = xp.sqrt(w)
    Xw = X * root
    return xp.dot(Xw, (Xw if X2 is None else as_f64(backend, X2) * root).T)


def squared_norm(X, weights, backend: Backend = NUMPY):
    """``x' W x`` for each row of ``X``, shape ``(n,)``."""
    xp = backend.xp
    return xp.sum(xp.square(as_f64(backend, X)) * as_f64(backend, weights), axis=1)


def gradients_weights(C, X, X2, a=None, d=None, ARD=False, backend: Backend = NUMPY):
    """Gradient for the weights: shape ``(input_dim,)`` when ``ARD``, otherwise a scalar."""
    xp = backend.xp
    X = as_f64(backend, X)
    X2 = X if X2 is None else as_f64(backend, X2)
    dw = xp.sum(xp.dot(C, X2) * X, axis=0)
    if a is not None:
        dw = dw + xp.dot(a, xp.square(X)) + xp.dot(d, xp.square(X2))
    return dw if ARD else xp.sum(dw)


def gradients_X(C, X, X2, weights, a=None, d=None, backend: Backend = NUMPY):
    """Gradient for ``X``, shape ``(n, input_dim)``.

    The gradient for ``X2`` is ``gradients_X(C.T, X2, X, weights, d, a)``.
    """
    xp = backend.xp
    X = as_f64(backend, X)
    if X2 is None:
        dX = xp.dot(C + C.T, X)
        a = None if a is None else a + d
    else:
        dX = xp.dot(C, as_f64(backend, X2))
    if a is not None:
        dX = dX + 2.0 * a[:, None] * X
    return dX * as_f64(backend, weights)


def gradients_weights_diag(c, X, ARD=False, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dKdiag * Kdiag)`` for the weights.

    On the diagonal ``s = p = q``, so ``c = dL_dKdiag * (dK/ds + dK/dp + dK/dq)``.
    """
    xp = backend.xp
    dw = xp.dot(c, xp.square(as_f64(backend, X)))
    return dw if ARD else xp.sum(dw)


def gradients_X_diag(c, X, weights, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dKdiag * Kdiag)`` for ``X``; ``c`` as in ``gradients_weights_diag``."""
    return 2.0 * c[:, None] * as_f64(backend, X) * as_f64(backend, weights)


def second_gradients_X(ds, dss, dsq, dps, dpq, X, X2, weights, backend: Backend = NUMPY):
    """The derivative of ``K`` for each dimension of ``X`` and then of ``X2``, shape ``(n, m, input_dim, input_dim)``.

    The arguments are the derivatives of ``K`` with respect to ``s``, and to the pairs ``s, s``, ``s, q``, ``p, s``
    and ``p, q``, each of shape ``(n, m)`` or a scalar. The last three are ``None`` if ``K`` does not use ``p`` and
    ``q``.
    """
    xp = backend.xp
    X = as_f64(backend, X)
    X2 = X if X2 is None else as_f64(backend, X2)
    w = as_f64(backend, weights) * xp.ones(X.shape[1])
    x = (X * w)[:, None, :, None]
    y = (X2 * w)[None, :, None, :]
    x_of_X2 = (X * w)[:, None, None, :]
    y_of_X = (X2 * w)[None, :, :, None]

    def each(c):
        return c * xp.ones((1, 1)) if xp.ndim(c) == 0 else c

    # ds/dX = W X2, dp/dX = 2 W X, ds/dX2 = W X and dq/dX2 = 2 W X2
    dK = each(ds)[:, :, None, None] * xp.diag(w) + each(dss)[:, :, None, None] * y_of_X * x_of_X2
    if dsq is not None:
        dK = dK + 2.0 * each(dsq)[:, :, None, None] * y_of_X * y
        dK = dK + 2.0 * each(dps)[:, :, None, None] * x * x_of_X2
        dK = dK + 4.0 * each(dpq)[:, :, None, None] * x * y
    return dK


def second_gradients_X_diag(ds, dss, dsq, dps, dpq, X, weights, backend: Backend = NUMPY):
    """``second_gradients_X`` where the two inputs are equal, shape ``(n, input_dim, input_dim)``.

    The derivatives of ``K`` have shape ``(n,)``.
    """
    xp = backend.xp
    X = as_f64(backend, X)
    w = as_f64(backend, weights) * xp.ones(X.shape[1])
    Xw = X * w
    c = dss if dsq is None else dss + 2.0 * dsq + 2.0 * dps + 4.0 * dpq
    return ds[:, None, None] * xp.diag(w) + c[:, None, None] * Xw[:, :, None] * Xw[:, None, :]
