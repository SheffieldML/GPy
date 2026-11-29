"""Pure NumPy/BLAS primitives for coregionalize reductions (CIP-000E).

Array-in / array-out helpers with no ``Kern`` / ``paramz`` coupling.

Index values are not inspected here (CIP-0016 rule R3). A value-range check
would branch on array contents, and under JAX an out-of-range one-hot gather
clamps silently. The kernel wrapper ``Coregionalize._check_index_range`` runs
that check before this function is called.
"""

from __future__ import annotations

from ...util.backend import NUMPY, Backend, as_f64


def gradient_reduce(dL_dK, index, index2, output_dim, backend: Backend = NUMPY):
    """Reduce a full ``dL_dK`` onto the ``output_dim × output_dim`` B-space.

    Implements the CIP-cited one-hot form matching GPy's historical layout::

        out = (O.T @ dL_dK @ O2).T

    where ``O[n, index[n]] = 1`` and ``O2[m, index2[m]] = 1``. The transpose
    matches ``_gradient_reduce_numpy`` / Cython, which store
    ``out[j, i] = sum dL_dK[n, m]`` over ``index[n] == i`` and
    ``index2[m] == j``.

    Parameters
    ----------
    dL_dK : array_like, shape (N, M)
    index : array_like, shape (N,)
        Integer output indices for rows of ``dL_dK``. Values must lie in
        ``[0, output_dim)``; the caller checks this.
    index2 : array_like, shape (M,)
        Integer output indices for columns of ``dL_dK``. Same requirement.
    output_dim : int
        Number of outputs ``D``.
    backend : Backend
        Array namespace (default NumPy).

    Returns
    -------
    out : array, shape (D, D)
    """
    xp = backend.xp
    dL_dK = as_f64(backend, dL_dK)
    # GPy stores index columns as floats; the one-hot gather needs integers.
    index = xp.reshape(xp.asarray(index), (-1,)).astype(int)
    index2 = xp.reshape(xp.asarray(index2), (-1,)).astype(int)
    D = int(output_dim)
    if dL_dK.ndim != 2:
        raise ValueError("dL_dK must be 2-D")
    N, M = dL_dK.shape
    if index.shape[0] != N or index2.shape[0] != M:
        raise ValueError("index / index2 length must match dL_dK shape")
    if D < 1:
        raise ValueError("output_dim must be >= 1")

    eye = xp.eye(D, dtype=xp.float64)
    O = eye[index]
    O2 = eye[index2]
    return (O.T @ dL_dK @ O2).T
