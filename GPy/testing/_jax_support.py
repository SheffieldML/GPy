"""Shared JAX backend for the CIP-0016 ops parity tests.

JAX is a test-only dependency (``[dependency-groups] jax``). Importing this
module does not import JAX; ``jax_backend()`` does, and skips the calling test
when JAX is absent.
"""

from functools import partial

import pytest

from GPy.util import normal_cdf_ops
from GPy.util.backend import Backend, Special


def jax_special(jnp):
    """The ``Special`` functions built from JAX primitives (CIP-0016 Phase 4b).

    ``log_ndtr`` and ``ndtr`` are JAX's own. The Cody helpers are the same branch-free code the
    NumPy backend runs, traced with ``jnp``.
    """
    import jax.scipy.special as jss

    return Special(
        jss.log_ndtr,
        jss.ndtr,
        partial(normal_cdf_ops.log_cdf_normal, jnp),
        partial(normal_cdf_ops.deriv_log_cdf_normal, jnp),
    )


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

    backend = Backend(
        jnp,
        jnp.linalg.cholesky,
        solve_triangular,
        jnp.linalg.qr,
        cho_solve,
        chol_inverse,
        jax_special(jnp),
    )
    return jax, jnp, backend
