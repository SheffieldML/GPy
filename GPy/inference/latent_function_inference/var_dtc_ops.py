"""Pure collapsed sparse-GP (VarDTC) primitives (CIP-0016 Phase 1 probe).

Array-in / array-out functions for the certain-inputs, homoscedastic-Gaussian
VarDTC bound with an RBF kernel. There is no ``Param``, ``Posterior`` or
``paramz`` coupling, no in-place mutation and no data-dependent control flow
(CIP-0016 rules R1-R3). Array and linear-algebra operations go through a
``Backend`` (rule R6) so that the same source runs on NumPy (the default) or on
any backend that supplies the same four callables, for example JAX in tests.

This module does not replace ``VarDTC``. It is the reference extraction used to
measure how far the collapsed sparse objective is from a JAX-compatible form.
"""

from __future__ import annotations

from typing import Any, NamedTuple
from collections.abc import Callable

import numpy as np
import scipy.linalg

from GPy.util.sparse_linalg import parse_sparse_linalg


class Backend(NamedTuple):
    """The thin array and linear-algebra layer (CIP-0016 rule R6)."""

    xp: Any
    cholesky: Callable  # lower factor, ``L @ L.T == A``
    solve_triangular: Callable  # ``(L, B, trans=False)`` for lower-triangular ``L``
    qr: Callable  # reduced QR, ``Q, R = qr(A)``


def _np_solve_triangular(L, B, trans=False):
    return scipy.linalg.solve_triangular(L, B, lower=True, trans=1 if trans else 0)


NUMPY = Backend(np, np.linalg.cholesky, _np_solve_triangular, np.linalg.qr)


class SparseConditionedState(NamedTuple):
    """Pytree-shaped conditioned state (rule R7): a tuple of arrays."""

    Lm: Any  # chol(Kmm + jitter I), lower, (M, M)
    LB: Any  # factor with ``LB @ LB.T == I + A``, lower, (M, M)
    woodbury_vector: Any  # (M, D)
    woodbury_inv: Any  # (M, M)


def rbf_gram(X, X2, variance, lengthscale, backend=NUMPY):
    """RBF Gram matrix ``variance * exp(-0.5 |x - x'|^2 / lengthscale^2)``."""
    xp = backend.xp
    A = X / lengthscale
    B = X2 / lengthscale
    sq = xp.sum(A * A, axis=1)[:, None] + xp.sum(B * B, axis=1)[None, :] - 2.0 * (A @ B.T)
    return variance * xp.exp(-0.5 * xp.maximum(sq, 0.0))


def factor_I_plus_FFt(F, sparse_linalg, backend=NUMPY):
    """Lower ``L`` with ``L @ L.T == I + F @ F.T`` and the Gram ``A = F @ F.T``.

    ``stable`` Cholesky-factors ``I + A``; ``lq`` takes the LQ factor of
    ``[I, F]`` and never forms ``I + A`` (CIP-0013).
    """
    mode = parse_sparse_linalg(sparse_linalg)
    xp = backend.xp
    M = F.shape[0]
    A = F @ F.T
    eye = xp.eye(M, dtype=F.dtype)
    if mode == "stable":
        return backend.cholesky(eye + A), A
    if mode == "lq":
        W = xp.concatenate([eye, F], axis=1)  # (M, M + N)
        _, R = backend.qr(W.T)
        L = R.T
        d = xp.diagonal(L)
        s = xp.where(d == 0.0, 1.0, xp.sign(d))
        return L * s[None, :], A
    raise NotImplementedError(f"sparse_linalg={mode!r} is not available in the pure ops layer")


def condition(
    X,
    Y,
    Z,
    variance,
    lengthscale,
    noise_variance,
    sparse_linalg="stable",
    const_jitter=1e-8,
    backend=NUMPY,
):
    """Collapsed sparse log marginal likelihood and conditioned state.

    Returns ``(log_marginal, SparseConditionedState)``.
    """
    xp = backend.xp
    N, D = Y.shape
    M = Z.shape[0]
    beta = 1.0 / xp.maximum(noise_variance, const_jitter)

    Kmm = rbf_gram(Z, Z, variance, lengthscale, backend) + const_jitter * xp.eye(M, dtype=Z.dtype)
    Kmn = rbf_gram(Z, X, variance, lengthscale, backend)
    Lm = backend.cholesky(Kmm)

    tmp = backend.solve_triangular(Lm, Kmn)  # Lm^{-1} Kmn, (M, N)
    F = tmp * xp.sqrt(beta)
    LB, A = factor_I_plus_FFt(F, sparse_linalg, backend)

    LBi_tmp = backend.solve_triangular(LB, tmp)  # LB^{-1} Lm^{-1} Kmn
    c = LBi_tmp @ (beta * Y)  # (M, D)
    data_fit = xp.sum(c * c)
    trYYT = xp.sum(Y * Y)
    psi0_sum = N * variance

    lik_1 = -0.5 * N * D * (xp.log(2.0 * np.pi) - xp.log(beta)) - 0.5 * beta * trYYT
    lik_2 = -0.5 * D * (beta * psi0_sum - xp.trace(A))
    lik_3 = -D * xp.sum(xp.log(xp.diagonal(LB)))
    lik_4 = 0.5 * data_fit
    lml = lik_1 + lik_2 + lik_3 + lik_4

    # Posterior: woodbury_vector = Lm^{-T} LB^{-T} c ; woodbury_inv = Lm^{-T} (I - B^{-1}) Lm^{-1}
    wv = backend.solve_triangular(Lm, backend.solve_triangular(LB, c, trans=True), trans=True)
    LBi = backend.solve_triangular(LB, xp.eye(M, dtype=Z.dtype))  # LB^{-1}
    Bi = LBi.T @ LBi  # B^{-1}
    Lmi = backend.solve_triangular(Lm, xp.eye(M, dtype=Z.dtype))
    winv = Lmi.T @ (xp.eye(M, dtype=Z.dtype) - Bi) @ Lmi
    return lml, SparseConditionedState(Lm, LB, wv, winv)


def predict(state, Xnew, Z, variance, lengthscale, backend=NUMPY):
    """Latent predictive mean ``(Nnew, D)`` and variance ``(Nnew,)``."""
    xp = backend.xp
    Kx = rbf_gram(Xnew, Z, variance, lengthscale, backend)
    mean = Kx @ state.woodbury_vector
    var = variance - xp.sum((Kx @ state.woodbury_inv) * Kx, axis=1)
    return mean, var
