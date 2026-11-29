"""Pure collapsed sparse-GP (VarDTC) primitives (CIP-0016 Phases 1 and 2).

Array-in / array-out functions for the certain-inputs, homoscedastic-Gaussian
VarDTC bound. The functions take the kernel matrices ``Kmm``, ``Kmn`` and
``Kdiag`` as arrays, so they contain no kernel code and work with any kernel.
There is no ``Param``, ``Posterior`` or ``paramz`` coupling, no in-place
mutation and no data-dependent control flow (CIP-0016 rules R1-R3). Array and
linear-algebra operations go through a ``Backend`` (rule R6): NumPy by default,
or any backend supplying the same callables, for example JAX in tests.

``VarDTC.inference`` delegates to ``condition_with_gradients`` for the
qualifying case and keeps its legacy path for everything else. The functions
here return the same gradients ``VarDTC`` has always produced, so the
hand-written gradients stay the reference (rule R8).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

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


class SparseGradients(NamedTuple):
    """Gradients of the log marginal likelihood, in ``VarDTC``'s conventions."""

    dL_dKmm: Any  # (M, M), symmetric convention (``kern.update_gradients_full``)
    dL_dKnm: Any  # (N, M), derivative with respect to ``Kmn.T``
    dL_dKdiag: Any  # (N,)
    dL_dnoise: Any  # scalar, derivative with respect to the noise variance
    dL_dm: Any  # (N, D), derivative with respect to the mean function values


class _Forward(NamedTuple):
    beta: Any
    Lm: Any
    LB: Any
    A: Any
    Lmi: Any
    LBi: Any
    LBi_Lmi_Kmn: Any
    c: Any  # LB^{-1} Lm^{-1} Kmn (beta Y), (M, D)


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


def _forward(Kmm, Kmn, Y, noise_variance, sparse_linalg, const_jitter, backend):
    xp = backend.xp
    M = Kmm.shape[0]
    eye = xp.eye(M, dtype=Kmm.dtype)
    beta = 1.0 / xp.maximum(noise_variance, const_jitter)
    Lm = backend.cholesky(Kmm + const_jitter * eye)
    Lmi_Kmn = backend.solve_triangular(Lm, Kmn)  # (M, N)
    LB, A = factor_I_plus_FFt(Lmi_Kmn * xp.sqrt(beta), sparse_linalg, backend)
    LBi_Lmi_Kmn = backend.solve_triangular(LB, Lmi_Kmn)
    c = LBi_Lmi_Kmn @ (beta * Y)
    return _Forward(
        beta,
        Lm,
        LB,
        A,
        backend.solve_triangular(Lm, eye),
        backend.solve_triangular(LB, eye),
        LBi_Lmi_Kmn,
        c,
    )


def _log_marginal(f, Kdiag, Y, backend):
    xp = backend.xp
    N, D = Y.shape
    lik_1 = -0.5 * N * D * (xp.log(2.0 * np.pi) - xp.log(f.beta)) - 0.5 * f.beta * xp.sum(Y * Y)
    lik_2 = -0.5 * D * (f.beta * xp.sum(Kdiag) - xp.trace(f.A))
    lik_3 = -D * xp.sum(xp.log(xp.diagonal(f.LB)))
    lik_4 = 0.5 * xp.sum(f.c * f.c)
    return lik_1 + lik_2 + lik_3 + lik_4


def _state(f, backend):
    wv = backend.solve_triangular(f.Lm, backend.solve_triangular(f.LB, f.c, trans=True), trans=True)
    eye = backend.xp.eye(f.Lm.shape[0], dtype=f.Lm.dtype)
    winv = f.Lmi.T @ (eye - f.LBi.T @ f.LBi) @ f.Lmi
    return SparseConditionedState(f.Lm, f.LB, wv, winv)


def _gradients(f, state, Kmn, Kdiag, Y, backend):
    xp = backend.xp
    N, D = Y.shape
    M = f.Lm.shape[0]
    eye = xp.eye(M, dtype=f.Lm.dtype)
    beta = f.beta
    VVT = beta * Y
    delit = f.c @ f.c.T
    data_fit = xp.trace(delit)
    DBi = f.LBi.T @ (D * eye + delit) @ f.LBi  # D*B^{-1} + B^{-1} P B^{-1}
    B = eye + f.A

    dL_dKmm = f.Lmi.T @ (-0.5 * DBi - 0.5 * D * B + D * eye) @ f.Lmi
    dL_dpsi2 = beta * 0.5 * (f.Lmi.T @ (D * eye - DBi) @ f.Lmi)
    dL_dKnm = VVT @ state.woodbury_vector.T + 2.0 * Kmn.T @ dL_dpsi2
    dL_dKdiag = xp.ones(N, dtype=Kmn.dtype) * (-0.5 * D * beta)

    # The Woodbury correction carries beta^2 (VVT has one beta; whitened features are built
    # from the unscaled Kmn), matching the fix for #1343.
    dL_dm = -beta * f.LBi_Lmi_Kmn.T @ (f.LBi_Lmi_Kmn @ VVT) + VVT

    trYYT = xp.sum(Y * Y)
    dL_dnoise = -0.5 * N * D * beta + 0.5 * trYYT * beta**2
    dL_dnoise = dL_dnoise + 0.5 * D * (xp.sum(Kdiag) * beta**2 - xp.trace(f.A) * beta)
    dL_dnoise = dL_dnoise + beta * (0.5 * xp.sum(f.A * DBi) - data_fit)
    return SparseGradients(dL_dKmm, dL_dKnm, dL_dKdiag, dL_dnoise, dL_dm)


def condition(Kmm, Kmn, Kdiag, Y, noise_variance, sparse_linalg="stable", const_jitter=1e-8, backend=NUMPY):
    """Collapsed sparse log marginal likelihood and conditioned state.

    ``Kmm`` is the raw inducing covariance (this function adds ``const_jitter``
    to its diagonal), ``Kmn`` is ``(M, N)``, ``Kdiag`` is ``(N,)``.
    Returns ``(log_marginal, SparseConditionedState)``.
    """
    f = _forward(Kmm, Kmn, Y, noise_variance, sparse_linalg, const_jitter, backend)
    return _log_marginal(f, Kdiag, Y, backend), _state(f, backend)


def condition_with_gradients(
    Kmm, Kmn, Kdiag, Y, noise_variance, sparse_linalg="stable", const_jitter=1e-8, backend=NUMPY
):
    """As ``condition``, plus the hand-written gradients (``VarDTC``'s grad_dict).

    Returns ``(log_marginal, SparseConditionedState, SparseGradients)``.
    """
    f = _forward(Kmm, Kmn, Y, noise_variance, sparse_linalg, const_jitter, backend)
    state = _state(f, backend)
    return _log_marginal(f, Kdiag, Y, backend), state, _gradients(f, state, Kmn, Kdiag, Y, backend)


def predict(state, Kxz, Kxx_diag, backend=NUMPY):
    """Latent predictive mean ``(Nnew, D)`` and variance ``(Nnew,)``.

    ``Kxz`` is ``(Nnew, M)`` and ``Kxx_diag`` is ``(Nnew,)``.
    """
    xp = backend.xp
    mean = Kxz @ state.woodbury_vector
    var = Kxx_diag - xp.sum((Kxz @ state.woodbury_inv) * Kxz, axis=1)
    return mean, var
