# Copyright (c) 2018, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
from .kern import Kern
import numpy as np
from GPy.core.parameterization.caching import Cache_this


class DiffKern(Kern):
    """
    Diff kernel is a thin wrapper for using partial derivatives of kernels as kernels. Eg. in combination with
    Multioutput kernel this allows the user to train GPs with observations of latent function and latent
    function derivatives. NOTE: DiffKern only works when used with Multioutput kernel. Do not use the kernel as standalone

    The parameters the kernel needs are:
    -'base_kern': a member of Kernel class that is used for observations
    -'dimension': integer that indigates in which dimensions the partial derivative observations are
    """

    def __init__(self, base_kern, dimension):
        super(DiffKern, self).__init__(base_kern.active_dims.size, base_kern.active_dims, name="DiffKern")
        # ``base_kern`` selects its own dimensions, so all of them are passed on.
        self._all_dims_active = np.arange(base_kern._all_dims_active.max() + 1)
        self.base_kern = base_kern
        self.dimension = dimension

    def parameters_changed(self):
        self.base_kern.parameters_changed()

    @Cache_this(limit=3, ignore_args=())
    def K(self, X, X2=None, dimX2=None):  # X in dimension self.dimension
        if X2 is None:
            X2 = X
        if dimX2 is None:
            dimX2 = self.dimension
        return self.base_kern.dK2_dXdX2(X, X2, self.dimension, dimX2)

    @Cache_this(limit=3, ignore_args=())
    def dK_dX(self, X, X2, dimX, dimX2=None):
        if dimX2 is None:
            dimX2 = self.dimension
        return self.base_kern.dK3_dXdXdX2(X, X2, dimX, self.dimension, dimX2)

    @Cache_this(limit=3, ignore_args=())
    def Kdiag(self, X):
        return self.base_kern.dK2_dXdX2diag(X, self.dimension, self.dimension)

    @Cache_this(limit=3, ignore_args=())
    def dK_dXdiag(self, X, dimX):
        return self.base_kern.dK3_dXdXdX2diag(X, dimX, self.dimension, self.dimension)

    @Cache_this(limit=3, ignore_args=())
    def dK_dX_wrap(self, X, X2):  # X in dimension self.dimension
        return self.base_kern.dK_dX(X, X2, self.dimension)

    @Cache_this(limit=3, ignore_args=())
    def dK_dX2_wrap(self, X, X2):  # X in dimension self.dimension
        return self.base_kern.dK_dX2(X, X2, self.dimension)

    @Cache_this(limit=3, ignore_args=())
    def dK2_dXdX2_wrap(self, X, X2, dimX):
        return self.base_kern.dK2_dXdX2(X, X2, dimX, self.dimension)

    @Cache_this(limit=3, ignore_args=())
    def dK2_dXdX_wrap(self, X, X2, dimX):
        return self.base_kern.dK2_dXdX(X, X2, dimX, self.dimension)

    def reset_gradients(self):
        self.base_kern.reset_gradients()

    @property
    def gradient(self):
        return self.base_kern.gradient

    @gradient.setter
    def gradient(self, gradient):
        self.base_kern.gradient = gradient

    def update_gradients_full(self, dL_dK, X, X2=None, dimX2=None):
        if X2 is None:
            X2 = X
        if dimX2 is None:
            dimX2 = self.dimension
        gradients = self.base_kern.dgradients2_dXdX2(X, X2, self.dimension, dimX2)
        self.base_kern.update_gradients_direct(*[self._convert_gradients(dL_dK, gradient) for gradient in gradients])

    def update_gradients_diag(self, dL_dK_diag, X):
        gradients = self.base_kern.dgradients2_dXdX2(X, X, self.dimension, self.dimension)
        self.base_kern.update_gradients_direct(
            *[self._convert_gradients(dL_dK_diag, gradient, f=np.diag) for gradient in gradients]
        )

    def update_gradients_dK_dX(self, dL_dK, X, X2=None):
        if X2 is None:
            X2 = X
        gradients = self.base_kern.dgradients_dX(X, X2, self.dimension)
        self.base_kern.update_gradients_direct(*[self._convert_gradients(dL_dK, gradient) for gradient in gradients])

    def update_gradients_dK_dX2(self, dL_dK, X, X2=None):
        gradients = self.base_kern.dgradients_dX2(X, X2, self.dimension)
        self.base_kern.update_gradients_direct(*[self._convert_gradients(dL_dK, gradient) for gradient in gradients])

    def gradients_X(self, dL_dK, X, X2=None):
        if X2 is None:
            dL_dK, X2 = dL_dK + dL_dK.T, X
        d = self.dimension
        return np.column_stack(
            [np.sum(dL_dK * self.base_kern.dK3_dXdXdX2(X, X2, q, d, d), axis=1) for q in range(X.shape[1])]
        )

    def gradients_X_diag(self, dL_dKdiag, X):
        # Both inputs of the covariance move, and contribute the same by symmetry.
        d = self.dimension
        return np.column_stack(
            [2.0 * dL_dKdiag * self.base_kern.dK3_dXdXdX2diag(X, q, d, d) for q in range(X.shape[1])]
        )

    def gradients_X2(self, dL_dK, X, X2):
        """For the covariance between ``base_kern`` and this kernel, not that of this kernel with itself."""
        tmp = self.base_kern.gradients_XX(dL_dK, X, X2)[:, :, self.dimension, :]
        return np.sum(tmp, axis=1)

    def _convert_gradients(self, l, g, f=lambda x: x):
        if type(g) is np.ndarray:
            return np.sum(f(l) * f(g))
        else:
            return np.array([np.sum(f(l) * f(gi)) for gi in g])
