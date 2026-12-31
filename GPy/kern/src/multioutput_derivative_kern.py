# Copyright (c) 2018, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np
from .kern import Kern
from .multioutput_kern import MultioutputKern, ZeroKern
from functools import partial


class KernWrapper(Kern):
    """
    The covariance between two different outputs, from functions for the covariance (``fk``), its derivative for one
    dimension of the first input (``fdk``), and the gradients of the parameters (``fug``).
    """

    def __init__(self, fk, fdk, fug, base_kern):
        self.fk = fk
        self.fdk = fdk
        self.fug = fug
        self.base_kern = base_kern
        super(KernWrapper, self).__init__(
            base_kern.active_dims.size, base_kern.active_dims, name="KernWrapper", useGPU=False
        )
        # ``base_kern`` selects its own dimensions, so all of them are passed on.
        self._all_dims_active = np.arange(base_kern._all_dims_active.max() + 1)

    def K(self, X, X2=None):
        return self.fk(X, X2=X2)

    def dK_dX(self, X, X2, dimX):
        return self.fdk(X, X2, dimX)

    def update_gradients_full(self, dL_dK, X, X2=None):
        return self.fug(dL_dK, X, X2=X2)

    def gradients_X(self, dL_dK, X, X2=None):
        # Off the diagonal of the covariance, so X2 is always given.
        return np.column_stack([np.sum(dL_dK * self.fdk(X, X2, q), axis=1) for q in range(X.shape[1])])

    @property
    def gradient(self):
        return self.base_kern.gradient

    @gradient.setter
    def gradient(self, gradient):
        self.base_kern.gradient = gradient


class MultioutputDerivativeKern(MultioutputKern):
    """
    Multioutput derivative kernel is a meta class for combining different kernels for multioutput GPs.
    Multioutput derivative kernel is only a thin wrapper for Multioutput kernel for user not having to define
    cross covariances.
    """

    def __init__(self, kernels, cross_covariances=None, name="MultioutputDerivativeKern"):
        # kernels contains a list of kernels as input,
        if cross_covariances is None:
            cross_covariances = {}
        if not isinstance(kernels, list):
            self.single_kern = True
            self.kern = kernels
            kernels = [kernels]
        else:
            self.single_kern = False
            self.kern = kernels
        # The combination kernel ALLWAYS puts the extra dimension last.
        # Thus, the index dimension of this kernel is always the last dimension
        # after slicing. This is why the index_dim is just the last column:
        self.index_dim = -1
        super(MultioutputKern, self).__init__(
            kernels=kernels, extra_dims=[self.index_dim], name=name, link_parameters=False
        )

        nl = len(kernels)

        # build covariance structure
        covariance = [[None for i in range(nl)] for j in range(nl)]
        linked = []
        for i in range(0, nl):
            unique = True
            for j in range(0, nl):
                if (i == j) or (kernels[i] is kernels[j]):
                    kern = kernels[i]
                    if i > j:
                        unique = False
                elif cross_covariances.get((i, j)) is not None:  # cross covariance is given
                    kern = cross_covariances.get((i, j))
                elif (kernels[i].name == "DiffKern") and (
                    kernels[i].base_kern == kernels[j]
                ):  # one is derivative of other
                    kern = KernWrapper(
                        kernels[i].dK_dX_wrap,
                        kernels[i].dK2_dXdX_wrap,
                        kernels[i].update_gradients_dK_dX,
                        kernels[j],
                    )
                    unique = False
                elif (kernels[j].name == "DiffKern") and (
                    kernels[j].base_kern == kernels[i]
                ):  # one is derivative of other
                    kern = KernWrapper(
                        kernels[j].dK_dX2_wrap,
                        kernels[j].dK2_dXdX2_wrap,
                        kernels[j].update_gradients_dK_dX2,
                        kernels[i],
                    )
                elif (
                    (kernels[i].name == "DiffKern")
                    and (kernels[j].name == "DiffKern")
                    and (kernels[i].base_kern == kernels[j].base_kern)
                ):  # both are partial derivatives
                    kern = KernWrapper(
                        partial(kernels[i].K, dimX2=kernels[j].dimension),
                        partial(kernels[i].dK_dX, dimX2=kernels[j].dimension),
                        partial(kernels[i].update_gradients_full, dimX2=kernels[j].dimension),
                        kernels[i].base_kern,
                    )
                    if i > j:
                        unique = False
                else:
                    kern = ZeroKern()
                covariance[i][j] = kern
            if unique is True:
                linked.append(i)
        self.covariance = covariance
        self.link_parameters(*[kernels[i] for i in linked])
