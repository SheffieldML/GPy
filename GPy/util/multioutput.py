import numpy as np
import warnings
import GPy


def index_to_slices(index):
    """
    take a numpy array of integers (index) and return a  nested list of slices such that the slices describe the start, stop points for each integer in the index.

    e.g.
    >>> index = np.asarray([0,0,0,1,1,1,2,2,2])
    returns
    >>> [[slice(0,3,None)],[slice(3,6,None)],[slice(6,9,None)]]

    or, a more complicated example
    >>> index = np.asarray([0,0,1,1,0,2,2,2,1,1])
    returns
    >>> [[slice(0,2,None),slice(4,5,None)],[slice(2,4,None),slice(8,10,None)],[slice(5,8,None)]]
    """
    if len(index) == 0:
        return []

    # contruct the return structure
    ind = np.asarray(index, dtype=int)
    ret = [[] for i in range(ind.max() + 1)]

    # find the switchpoints
    ind_ = np.hstack((ind, ind[0] + ind[-1] + 1))
    switchpoints = np.nonzero(ind_ - np.roll(ind_, +1))[0]

    [
        ret[ind_i].append(slice(*indexes_i))
        for ind_i, indexes_i in zip(
            ind[switchpoints[:-1]], zip(switchpoints, switchpoints[1:], strict=False), strict=False
        )
    ]
    return ret


def index_to_groups(index):
    """
    The positions of each integer in the index, in the same order as :func:`index_to_slices`.

    >>> index_to_groups(np.asarray([0, 0, 1, 1, 0]))
    [array([0, 1, 4]), array([2, 3])]
    """
    empty = [np.empty(0, dtype=int)]
    return [np.concatenate(empty + [np.arange(s.start, s.stop) for s in slices]) for slices in index_to_slices(index)]


def get_slices(input_list):
    len(input_list)
    _s = [0] + [_x.shape[0] for _x in input_list]
    _s = np.cumsum(_s)
    slices = [slice(a, b) for a, b in zip(_s[:-1], _s[1:], strict=False)]
    return slices


def build_XY(input_list, output_list=None, index=None):
    num_outputs = len(input_list)
    if output_list is not None:
        if num_outputs != len(output_list):
            raise ValueError(
                f"build_XY: len(X_list)={num_outputs} != len(Y_list)={len(output_list)}. "
                "Pass one array per output for both lists (#942)."
            )
        x_rows = [_x.shape[0] for _x in input_list]
        y_rows = [_y.shape[0] for _y in output_list]
        if x_rows != y_rows:
            raise ValueError(
                f"build_XY: per-output row counts must match between X_list and Y_list "
                f"(X rows={x_rows}, Y rows={y_rows}). "
                "GPCoregionalizedRegression expects a list of arrays per output, not a "
                "single stacked multi-column matrix (#942)."
            )
        Y = np.vstack(output_list)
    else:
        Y = None

    if index is not None:
        assert len(index) == num_outputs
        I = np.hstack([np.repeat(j, _x.shape[0]) for _x, j in zip(input_list, index, strict=False)])
    else:
        I = np.hstack([np.repeat(j, _x.shape[0]) for _x, j in zip(input_list, range(num_outputs), strict=False)])

    X = np.vstack(input_list)
    if X.shape[0] != I.shape[0]:
        raise ValueError(
            f"build_XY: stacked X has {X.shape[0]} rows but output-index has {I.shape[0]}. "
            "Pass X_list/Y_list as lists with one array per output (#942)."
        )
    X = np.hstack([X, I[:, None]])

    return X, Y, I[:, None]  # slices


def prepare_Xnew(Xnew, Y_metadata=None):
    """
    Prepare test inputs for multi-output / coregionalized prediction.

    If ``Xnew`` is a list of per-output arrays (same convention as the
    constructors), stack them and append an output-index column via
    :func:`build_XY`. When ``Y_metadata`` is omitted, it is filled with
    ``{'output_index': ...}`` matching that column.

    Returns ``(Xnew, Y_metadata)``.
    """
    if isinstance(Xnew, list):
        Xnew, _, ind = build_XY(Xnew, None)
        if Y_metadata is None:
            Y_metadata = {"output_index": ind}
    return Xnew, Y_metadata


def coerce_coregionalized_XY(X, Y, output_index=None):
    """
    Coerce list-of-arrays or stacked arrays for coregionalized ``set_XY``.

    Returns ``(X, Y, output_index)``. Either ``X`` or ``Y`` may be ``None``
    (leave that side unchanged). Mixing a list with a non-list for the
    arguments being updated raises ``TypeError``.
    """
    x_list = isinstance(X, list)
    y_list = isinstance(Y, list)
    if x_list and y_list:
        return build_XY(X, Y)
    if x_list and Y is not None and not y_list:
        raise TypeError("If X is a list, Y must be a list or None")
    if y_list and X is not None and not x_list:
        raise TypeError("If Y is a list, X must be a list or None")
    if x_list:
        X, _, output_index = build_XY(X, None)
        return X, Y, output_index
    if y_list:
        dummy = [np.zeros((y.shape[0], 1)) for y in Y]
        _, Y, output_index = build_XY(dummy, Y)
        return X, Y, output_index
    if X is not None:
        output_index = np.asarray(X[:, -1:], dtype=int)
    return X, Y, output_index


def build_likelihood(Y_list, noise_index, likelihoods_list=None):
    Ny = len(Y_list)
    if likelihoods_list is None:
        likelihoods_list = [
            GPy.likelihoods.Gaussian(name=f"Gaussian_noise_{j}") for y, j in zip(Y_list, range(Ny), strict=False)
        ]
    else:
        assert len(likelihoods_list) == Ny
    # likelihood = GPy.likelihoods.mixed_noise.MixedNoise(likelihoods_list=likelihoods_list, noise_index=noise_index)
    likelihood = GPy.likelihoods.mixed_noise.MixedNoise(likelihoods_list=likelihoods_list)
    return likelihood


def ICM(input_dim, num_outputs, kernel, W_rank=1, W=None, kappa=None, name="ICM"):
    """
    Builds a kernel for an Intrinsic Coregionalization Model

    :input_dim: Input dimensionality (does not include dimension of indices)
    :num_outputs: Number of outputs
    :param kernel: kernel that will be multiplied by the coregionalize kernel (matrix B).
    :type kernel: a GPy kernel
    :param W_rank: number tuples of the corregionalization parameters 'W'
    :type W_rank: integer
    """
    if kernel.input_dim != input_dim:
        kernel.input_dim = input_dim
        warnings.warn("kernel's input dimension overwritten to fit input_dim parameter.", stacklevel=2)

    K = kernel.prod(
        GPy.kern.Coregionalize(
            1,
            num_outputs,
            active_dims=[input_dim],
            rank=W_rank,
            W=W,
            kappa=kappa,
            name="B",
        ),
        name=name,
    )
    return K


def LCM(input_dim, num_outputs, kernels_list, W_rank=1, name="ICM"):
    """
    Builds a kernel for an Linear Coregionalization Model

    :input_dim: Input dimensionality (does not include dimension of indices)
    :num_outputs: Number of outputs
    :param kernel: kernel that will be multiplied by the coregionalize kernel (matrix B).
    :type kernel: a GPy kernel
    :param W_rank: number tuples of the corregionalization parameters 'W'
    :type W_rank: integer
    """
    len(kernels_list)
    K = ICM(input_dim, num_outputs, kernels_list[0], W_rank, name=f"{name}{0}")
    j = 1
    for kernel in kernels_list[1:]:
        K += ICM(input_dim, num_outputs, kernel, W_rank, name=f"{name}{j}")
        j += 1
    return K


def Private(input_dim, num_outputs, kernel, output, kappa=None, name="X"):
    """
    Builds a kernel for an Intrinsic Coregionalization Model

    :input_dim: Input dimensionality
    :num_outputs: Number of outputs
    :param kernel: kernel that will be multiplied by the coregionalize kernel (matrix B).
    :type kernel: a GPy kernel
    :param W_rank: number tuples of the corregionalization parameters 'W'
    :type W_rank: integer
    """
    K = ICM(input_dim, num_outputs, kernel, W_rank=1, kappa=kappa, name=name)
    K.B.W.fix(0)
    _range = range(num_outputs)
    _range.pop(output)
    for j in _range:
        K.B.kappa[j] = 0
        K.B.kappa[j].fix()
    return K
