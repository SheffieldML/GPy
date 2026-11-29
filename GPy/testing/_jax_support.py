"""Shared JAX backend for the CIP-0016 ops parity tests.

JAX is a test-only dependency (``[dependency-groups] jax``). Importing this
module does not import JAX; ``jax_backend()`` does, and skips the calling test
when JAX is absent.
"""

import pytest

from GPy.util.backend import Backend


def jax_backend():
    """Return ``(jax, jnp, backend)`` with float64 enabled.

    The backend has the same fields as ``GPy.util.backend.NUMPY``, built from
    JAX primitives. Call this before creating any JAX arrays, so the x64 flag
    applies to them.
    """
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jax.scipy.linalg as jsl

    def solve_triangular(L, B, trans=False):
        return jsl.solve_triangular(L, B, lower=True, trans=1 if trans else 0)

    def cho_solve(L, B):
        return jsl.cho_solve((L, True), B)

    def chol_inverse(L):
        return jsl.cho_solve((L, True), jnp.eye(L.shape[0], dtype=L.dtype))

    backend = Backend(jnp, jnp.linalg.cholesky, solve_triangular, jnp.linalg.qr, cho_solve, chol_inverse)
    return jax, jnp, backend
