# Copyright (c) 2018, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from .kern import Kern, CombinationKernel
import itertools
import numpy as np
from ...util.multioutput import index_to_slices
from GPy.core.parameterization.caching import Cache_this


class ZeroKern(Kern):
    def __init__(self):
        super(ZeroKern, self).__init__(1, None, name="ZeroKern", useGPU=False)

    def K(self, X, X2=None):
        if X2 is None:
            X2 = X
        return np.zeros((X.shape[0], X2.shape[0]))

    def Kdiag(self, X):
        return np.zeros(X.shape[0])

    def update_gradients_full(self, dL_dK, X, X2=None):
        return np.zeros(dL_dK.shape)

    def update_gradients_diag(self, dL_dKdiag, X):
        pass  # no parameters

    def gradients_X(self, dL_dK, X, X2=None):
        return np.zeros((X.shape[0], X.shape[1]))

    def gradients_X_diag(self, dL_dKdiag, X):
        return np.zeros(X.shape)

    @property
    def gradient(self):
        return np.empty((1, 0))

    @gradient.setter
    def gradient(self, gradient):
        pass


class MultioutputKern(CombinationKernel):
    """
    Multioutput kernel is a meta class for combining different kernels for multioutput GPs.

    As an example let us have inputs x1 for output 1 with covariance k1 and x2 for output 2 with covariance k2.
    In addition, we need to define the cross covariances k12(x1,x2) and k21(x2,x1). Then the kernel becomes:
    k([x1,x2],[x1,x2]) = [k1(x1,x1) k12(x1, x2); k21(x2, x1), k2(x2,x2)]

    For  the kernel, the kernels of outputs are given as list in param "kernels" and cross covariances are
    given in param "cross_covariances" as a dictionary of tuples (i,j) as keys. If no cross covariance is given,
    it defaults to zero, as in k12(x1,x2)=0.

    In the cross covariance dictionary, the value needs to be a struct with elements
    -'kernel': a member of Kernel class that stores the hyper parameters to be updated when optimizing the GP
    -'K': function defining the cross covariance
    -'update_gradients_full': a function to be used for updating gradients
    -'gradients_X': gives a gradient of the cross covariance with respect to the first input
    """

    def __init__(self, kernels, cross_covariances=None, name="MultioutputKern"):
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
                if i == j or (kernels[i] is kernels[j]):
                    covariance[i][j] = kernels[i]
                    if i > j:
                        unique = False
                elif cross_covariances.get((i, j)) is not None:  # cross covariance is given
                    covariance[i][j] = cross_covariances.get((i, j))
                else:  # zero covariance structure
                    covariance[i][j] = ZeroKern()
            if unique is True:
                linked.append(i)
        self.covariance = covariance
        self.link_parameters(*[kernels[i] for i in linked])

    def _blocks(self, X, X2):
        """
        The blocks of the covariance, as ``(kernel, rows, columns, X2 of the block)``.

        If ``X2`` is ``None``, so is that of a block on the diagonal: the covariance of ``White`` depends on it.
        """
        slices = index_to_slices(X[:, self.index_dim])
        other = X if X2 is None else X2
        slices2 = index_to_slices(other[:, self.index_dim])
        for j, columns_of_output in enumerate(slices2):
            for i, rows_of_output in enumerate(slices):
                for columns in columns_of_output:
                    for rows in rows_of_output:
                        block_X2 = other[columns, :]
                        if X2 is None and rows == columns:
                            block_X2 = None
                        yield self.covariance[i][j], rows, columns, block_X2

    @Cache_this(limit=3, ignore_args=())
    def K(self, X, X2=None):
        target = np.zeros((X.shape[0], X.shape[0] if X2 is None else X2.shape[0]))
        for kern, rows, columns, block_X2 in self._blocks(X, X2):
            target[rows, columns] = kern.K(X[rows, :], block_X2)
        return target

    @Cache_this(limit=3, ignore_args=())
    def Kdiag(self, X):
        slices = index_to_slices(X[:, self.index_dim])
        kerns = itertools.repeat(self.kern) if self.single_kern else self.kern
        target = np.zeros(X.shape[0])
        for kern, slices_i in zip(kerns, slices, strict=False):
            for s in slices_i:
                np.copyto(target[s], kern.Kdiag(X[s]))
        return target

    @Cache_this(limit=3, ignore_args=())
    def dK_dX(self, X, X2, dimX):
        """
        Compute the derivative of K with respect to:
            dimension dimX of set X.
        """
        if X2 is None:
            X2 = X
        slices = index_to_slices(X[:, self.index_dim])
        slices2 = index_to_slices(X2[:, self.index_dim])

        target = np.zeros((X.shape[0], X2.shape[0]))
        for j in range(len(slices2)):
            for i in range(len(slices)):
                for l in range(len(slices2[j])):
                    for k in range(len(slices[i])):
                        cov_dK_dX = self.covariance[i][j].dK_dX(X[slices[i][k], :], X2[slices2[j][l], :], dimX)
                        target.__setitem__((slices[i][k], slices2[j][l]), cov_dK_dX)
        return target

    @Cache_this(limit=3, ignore_args=())
    def dK_dXdiag(self, X, dimX):
        """
        Compute the derivative of K with respect to:
            dimension dimX of set X.
        """
        slices = index_to_slices(X[:, self.index_dim])
        kerns = itertools.repeat(self.kern) if self.single_kern else self.kern
        target = np.zeros(X.shape[0])
        for kern, slices_i in zip(kerns, slices, strict=False):
            for s in slices_i:
                np.copyto(target[s], kern.dK_dXdiag(X[s], dimX))
        return target

    def _update_gradients_full_wrapper(self, kern, dL_dK, X, X2):
        gradient = kern.gradient.copy()
        kern.update_gradients_full(dL_dK, X, X2)
        kern.gradient += gradient

    def _update_gradients_diag_wrapper(self, kern, dL_dKdiag, X):
        gradient = kern.gradient.copy()
        kern.update_gradients_diag(dL_dKdiag, X)
        kern.gradient += gradient

    def reset_gradients(self):
        for kern in [self.kern] if self.single_kern else self.kern:
            kern.reset_gradients()

    def update_gradients_full(self, dL_dK, X, X2=None):
        self.reset_gradients()
        for kern, rows, columns, block_X2 in self._blocks(X, X2):
            self._update_gradients_full_wrapper(kern, dL_dK[rows, columns], X[rows, :], block_X2)

    def update_gradients_diag(self, dL_dKdiag, X):
        slices = index_to_slices(X[:, self.index_dim])

        self.reset_gradients()
        for i in range(len(slices)):
            for k in range(len(slices[i])):
                self._update_gradients_diag_wrapper(self.covariance[i][i], dL_dKdiag[slices[i][k]], X[slices[i][k], :])

    def gradients_X(self, dL_dK, X, X2=None):
        target = np.zeros(X.shape)
        for kern, rows, columns, block_X2 in self._blocks(X, X2):
            dL_dblock = dL_dK[rows, columns]
            if X2 is None and block_X2 is not None:
                # The block on the other side of the diagonal depends on the same inputs.
                dL_dblock = dL_dblock + dL_dK[columns, rows].T
            target[rows, :] += kern.gradients_X(dL_dblock, X[rows, :], block_X2)
        return target

    def gradients_X_diag(self, dL_dKdiag, X):
        target = np.zeros(X.shape)
        for i, rows_of_output in enumerate(index_to_slices(X[:, self.index_dim])):
            for rows in rows_of_output:
                target[rows, :] = self.covariance[i][i].gradients_X_diag(dL_dKdiag[rows], X[rows, :])
        return target
