# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
"""Shared sparse inducing-side factorisation helpers (CIP-0013).

Tokens match GPc / GPc CIP-0016: ``lq`` | ``stable`` | ``legacy``.
LQ factorisation follows Seeger et al. (2017) / GPc CIP-001B.
"""

from __future__ import annotations

from .backend import NUMPY, Backend, as_f64

_CANONICAL = frozenset({"lq", "stable", "legacy"})
_ALIASES = {
    "stablefactor": "stable",
    "chol": "stable",
    "gram": "legacy",
}


def parse_sparse_linalg(mode: str) -> str:
    """Return canonical ``lq`` | ``stable`` | ``legacy``.

    Case-insensitive. Read aliases: ``stablefactor``/``chol`` → ``stable``,
    ``gram`` → ``legacy``.
    """
    if not isinstance(mode, str):
        raise TypeError(f"sparse_linalg must be a string, got {type(mode)!r}")
    key = mode.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _CANONICAL:
        raise ValueError(f"sparse_linalg={mode!r} is not supported. Use 'lq', 'stable', or 'legacy'.")
    return key


def lq_factor(W, normalize_signs: bool = True, backend: Backend = NUMPY):
    """Factor wide ``W`` (m×n, n≥m) as ``W = L @ Q``.

    Uses QR of ``W.T`` (NumPy has no ``gelqf``). Rows of ``Q`` are orthonormal.
    When ``normalize_signs`` is True (default), flip rows so ``diag(L) > 0``.
    The QR goes through ``backend`` (CIP-0016 rule R6).
    """
    xp = backend.xp
    W = as_f64(backend, W)
    m, n = W.shape
    if n < m:
        raise ValueError(f"lq_factor expects wide matrix (n>=m); got shape {W.shape}")
    # W.T = Qr @ Rr  ⇒  W = Rr.T @ Qr.T
    Qr, Rr = backend.qr(W.T)
    L = Rr.T
    Q = Qr.T
    if normalize_signs:
        # Flip the sign of column j of L and row j of Q together: L @ Q (= W) is unchanged,
        # and diag(L) becomes positive. Scaling rows of L here would break L @ Q = W.
        s = xp.sign(xp.diagonal(L))
        s = xp.where(s == 0.0, 1.0, s)
        L = L * s[None, :]
        Q = s[:, None] * Q
    return L, Q


def lq_adjoint(L, Q, Lbar, Qbar, backend: Backend = NUMPY):
    """Seeger §4.3 reverse-mode: cotangents of ``L,Q`` → cotangent of ``W=LQ``.

    Parameters
    ----------
    L : (m, m) lower triangular
    Q : (m, n) with orthonormal rows
    Lbar, Qbar : same shapes as L, Q
    backend : Backend
        Array namespace and triangular solve (default NumPy).

    Returns
    -------
    Wbar : (m, n)
    """
    xp = backend.xp
    L = as_f64(backend, L)
    Q = as_f64(backend, Q)
    Lbar = as_f64(backend, Lbar)
    Qbar = as_f64(backend, Qbar)
    # M = L.T @ Lbar - Qbar @ Q.T
    M = L.T @ Lbar - Qbar @ Q.T
    # copyltu(M): keep lower incl. diag, mirror to upper
    Msym = xp.tril(M) + xp.tril(M, -1).T
    # S = Qbar + copyltu(M) @ Q
    S = Qbar + Msym @ Q
    # Wbar = L^{-T} S, a lower-triangular solve with transpose
    return backend.solve_triangular(L, S, trans=True)


def lq_identity_factor(F, A, backend: Backend = NUMPY):
    """Lower ``L`` of ``[I, F] = L @ Q``, with a positive diagonal, given the Gram ``A = F @ F.T``.

    For callers that do not need ``Q``, which is most of the cost of ``lq_factor``.
    """
    if backend.lq_identity is not None:
        return backend.lq_identity(F, A)
    W = backend.xp.concatenate([backend.xp.eye(F.shape[0], dtype=F.dtype), F], axis=1)
    return lq_factor(W, backend=backend)[0]


def factor_I_plus_AA(features, mode: str, backend: Backend = NUMPY, return_Q: bool = True):
    """Factor ``I + F F.T`` for ``F`` shape (m, n).

    Returns
    -------
    L : (m, m) lower factor (Cholesky or LQ ``L``)
    A : (m, m) Gram ``F @ F.T`` (kept for callers that need ``trace(A)``)
    Q : (m, m+n) or None — LQ orthogonal factor when ``mode=='lq'`` and ``return_Q``
    """
    xp = backend.xp
    mode = parse_sparse_linalg(mode)
    F = as_f64(backend, features)
    m = F.shape[0]
    A = F @ F.T
    if mode == "stable":
        L = backend.cholesky(xp.eye(m) + A)
        return L, A, None
    if mode == "lq" and not return_Q:
        return lq_identity_factor(F, A, backend), A, None
    if mode == "lq":
        W = xp.concatenate([xp.eye(m), F], axis=1)
        L, Q = lq_factor(W, backend=backend)
        return L, A, Q
    raise NotImplementedError(
        "sparse_linalg='legacy' is not implemented in GPy yet (CIP-0013 Phase B). Use 'lq' or 'stable'."
    )
