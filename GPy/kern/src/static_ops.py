"""Pure NumPy primitives for the Bias and White kernels (CIP-0016 Phase 3).

``Bias``: constant ``variance`` everywhere. ``White``: ``variance`` on the
diagonal of a self-covariance and zero otherwise.

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

from ...util.backend import NUMPY, Backend, as_f64, as_scalar


def static_kdiag(n, variance, backend: Backend = NUMPY):
    """Diagonal shared by Bias and White: ``variance`` repeated ``n`` times."""
    xp = backend.xp
    return xp.full(int(n), as_scalar(backend, variance), dtype=xp.float64)


def bias_K(n, m, variance, backend: Backend = NUMPY):
    """Bias Gram matrix of shape ``(n, m)``: every entry is ``variance``."""
    xp = backend.xp
    return xp.full((int(n), int(m)), as_scalar(backend, variance), dtype=xp.float64)


def bias_gradient_variance(dL_dK, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``variance``: the sum of ``dL_dK``."""
    return backend.xp.sum(as_f64(backend, dL_dK))


def white_K(n, m, variance, same_inputs, backend: Backend = NUMPY):
    """White Gram matrix of shape ``(n, m)``.

    ``same_inputs`` is true when ``X2`` is ``None``. Then the result is ``variance * I``.
    Otherwise it is zero.
    """
    xp = backend.xp
    if same_inputs:
        return xp.eye(int(n), dtype=xp.float64) * as_scalar(backend, variance)
    return xp.zeros((int(n), int(m)), dtype=xp.float64)


def white_gradient_variance(dL_dK, same_inputs, backend: Backend = NUMPY):
    """Gradient of ``sum(dL_dK * K)`` with respect to ``variance``.

    The trace of ``dL_dK`` when ``same_inputs``, zero otherwise (the off-diagonal is zero).
    """
    if same_inputs:
        return backend.xp.trace(as_f64(backend, dL_dK))
    return backend.xp.asarray(0.0, dtype=backend.xp.float64)
