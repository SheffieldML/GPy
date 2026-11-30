"""
Created on 24 Feb 2014

@author: maxz
"""

import numpy as np
from .rng import as_rng
import warnings
from ..util.pca import PCA
from .deprecation import warn_deprecated


def initialize_latent(init, input_dim, Y, rng=None):
    """
    :param init: initialization method for the latent space, 'PCA' or 'random'
    """
    rng_gen = as_rng(rng)
    Xr = np.asfortranarray(rng_gen.normal(0, 1, (Y.shape[0], input_dim)))
    if init == "PCA":
        p = PCA(Y)
        PC = p.project(Y, min(input_dim, Y.shape[1]))
        Xr[: PC.shape[0], : PC.shape[1]] = PC
        var = 0.1 * p.fracs[:input_dim]
    elif init == "empirical_samples":
        # dealing with depcrecated initialization method
        # should be remove along the next major release
        warn_deprecated("init-empirical-samples")

        from ..util.linalg import tdot
        from ..util import diag

        YYT = tdot(Y)
        diag.add(YYT, 1e-6)
        EMP = np.asfortranarray(rng_gen.multivariate_normal(np.zeros(Y.shape[0]), YYT, min(input_dim, Y.shape[1])).T)
        Xr[: EMP.shape[0], : EMP.shape[1]] = EMP
        var = rng_gen.uniform(0.5, 1.5, input_dim)
    elif init in ("random", "rand"):
        # 'rand' is a long-standing alias used by SSGPLVM / examples (#1210).
        var = Xr.var(0)
    else:
        warnings.warn(
            f"{init!r} is not a valid initialization method; use 'PCA' or 'random'. Falling back to random.",
            UserWarning,
            stacklevel=2,
        )
        var = Xr.var(0)

    Xr -= Xr.mean(0)
    Xr /= Xr.std(0)

    return Xr, var / var.max()
