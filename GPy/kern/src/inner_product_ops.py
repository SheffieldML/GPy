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
