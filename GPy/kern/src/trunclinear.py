# Copyright (c) 2012, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)


import numpy as np
from .inner_product import InnerProduct
from .kern import Kern
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp


class TruncLinear(InnerProduct):
    """
    Truncated Linear kernel

    .. math::

       k(x,y) = \\sum_{i=1}^input_dim \\sigma^2_i \\max(0, (x_i - \\delta_i)(y_i - \\delta_i))

    :param input_dim: the number of input dimensions
    :type input_dim: int
    :param variances: the vector of variances :math:`\\sigma^2_i`
    :type variances: array or list of the appropriate size (or float if there
                     is only one variance parameter)
    :param delta: the offsets :math:`\\delta_i`, zero by default
    :type delta: array or list of the appropriate size (or float if there is
                 only one variance parameter)
    :param ARD: Auto Relevance Determination. If False, the kernel has only one
                variance parameter \\sigma^2, otherwise there is one variance
                parameter per dimension.
    :type ARD: Boolean
    :rtype: kernel object

    As ``max(0, u v)`` is the inner product of ``[max(0, u), max(0, -u)]`` and
    ``[max(0, v), max(0, -v)]``, this is a linear kernel on twice as many features.

    """

    def __init__(self, input_dim, variances=None, delta=None, ARD=False, active_dims=None, name="linear"):
        super(TruncLinear, self).__init__(input_dim, active_dims, name)
        self.ARD = ARD
        size = self.input_dim if ARD else 1
        variances = np.ones(size) if variances is None else np.asarray(variances)
        delta = np.zeros(size) if delta is None else np.asarray(delta)
        if ARD:
            assert variances.size == size, "bad number of variances, need one ARD variance per input_dim"
        else:
            assert variances.size == size, "Only one variance needed for non-ARD kernel"

        self.variances = Param("variances", variances, Logexp())
        self.delta = Param("delta", delta)
        self.link_parameter(self.variances)
        self.link_parameter(self.delta)

    def _features(self, X):
        U = X - self.delta.values
        return np.hstack([np.maximum(U, 0.0), np.maximum(-U, 0.0)])

    def _feature_weights(self):
        return np.tile(self.variances.values, 2) if self.ARD else self.variances.values

    def _features_to_X(self, dF, X):
        U = X - self.delta.values
        return dF[:, : self.input_dim] * (U > 0) - dF[:, self.input_dim :] * (U < 0)

    def _features_to_weights(self, dw):
        return dw[: self.input_dim] + dw[self.input_dim :] if self.ARD else dw

    def _k(self, s, p, q):
        return s

    def _k_diag(self, p):
        return p

    def _contract(self, dL_dK, X, X2):
        return dL_dK, None, None

    def _contract_diag(self, dL_dKdiag, p):
        return dL_dKdiag

    def _set_delta_gradient(self, *dX):
        # K depends on delta only through X - delta and X2 - delta.
        ddelta = -sum(g.sum(axis=0) for g in dX)
        self.delta.gradient = ddelta if self.ARD else ddelta.sum()

    def update_gradients_full(self, dL_dK, X, X2=None):
        super().update_gradients_full(dL_dK, X, X2)
        dX, dX2 = self.gradients_X_X2(dL_dK, X, X2)
        self._set_delta_gradient(dX) if X2 is None else self._set_delta_gradient(dX, dX2)

    def update_gradients_diag(self, dL_dKdiag, X):
        super().update_gradients_diag(dL_dKdiag, X)
        self._set_delta_gradient(self.gradients_X_diag(dL_dKdiag, X))

    def input_sensitivity(self):
        return np.ones(self.input_dim) * self.variances


class TruncLinear_inf(Kern):
    """
    Truncated Linear kernel

    .. math::

       k(x,y) = \\sum_{i=1}^input_dim \\sigma^2_i \\max(0, x_iy_i - \\sigma_q)

    :param input_dim: the number of input dimensions
    :type input_dim: int
    :param variances: the vector of variances :math:`\\sigma^2_i`
    :type variances: array or list of the appropriate size (or float if there
                     is only one variance parameter)
    :param ARD: Auto Relevance Determination. If False, the kernel has only one
                variance parameter \\sigma^2, otherwise there is one variance
                parameter per dimension.
    :type ARD: Boolean
    :rtype: kernel object

    """

    def __init__(self, input_dim, interval, variances=None, ARD=False, active_dims=None, name="linear"):
        super(TruncLinear_inf, self).__init__(input_dim, active_dims, name)
        self.interval = interval
        self.ARD = ARD
        if not ARD:
            if variances is not None:
                variances = np.asarray(variances)
                assert variances.size == 1, "Only one variance needed for non-ARD kernel"
            else:
                variances = np.ones(1)
        else:
            if variances is not None:
                variances = np.asarray(variances)
                assert variances.size == self.input_dim, "bad number of variances, need one ARD variance per input_dim"
            else:
                variances = np.ones(self.input_dim)

        self.variances = Param("variances", variances, Logexp())
        self.link_parameter(self.variances)

    #     @Cache_this(limit=3)
    def K(self, X, X2=None):
        tmp = self._product(X, X2)
        return (self.variances * tmp).sum(axis=-1)

    #     @Cache_this(limit=3)
    def _product(self, X, X2=None):
        if X2 is None:
            X2 = X
        X_X2 = X[:, None, :] - X2[None, :, :]
        tmp = (
            np.abs(X_X2**3) / 6
            + np.einsum("nq,mq->nmq", X, X2) * (self.interval[1] - self.interval[0])
            - (X[:, None, :] + X2[None, :, :])
            * (self.interval[1] * self.interval[1] - self.interval[0] * self.interval[0])
            / 2
            + (self.interval[1] ** 3 - self.interval[0] ** 3) / 3.0
        )
        return tmp

    def Kdiag(self, X):
        tmp = (
            np.square(X) * (self.interval[1] - self.interval[0])
            - X * (self.interval[1] * self.interval[1] - self.interval[0] * self.interval[0])
            + (self.interval[1] ** 3 - self.interval[0] ** 3) / 3
        )
        return (self.variances * tmp).sum(axis=-1)

    def update_gradients_full(self, dL_dK, X, X2=None):
        dK_dvar = self._product(X, X2)
        if self.ARD:
            self.variances.gradient[:] = np.einsum("nmq,nm->q", dK_dvar, dL_dK)
        else:
            self.variances.gradient[:] = np.einsum("nmq,nm->", dK_dvar, dL_dK)

    def update_gradients_diag(self, dL_dKdiag, X):
        tmp = (
            np.square(X) * (self.interval[1] - self.interval[0])
            - X * (self.interval[1] * self.interval[1] - self.interval[0] * self.interval[0])
            + (self.interval[1] ** 3 - self.interval[0] ** 3) / 3
        )
        if self.ARD:
            self.variances.gradient[:] = np.einsum("nq,n->q", tmp, dL_dKdiag)
        else:
            self.variances.gradient[:] = np.einsum("nq,n->", tmp, dL_dKdiag)

    def gradients_X(self, dL_dK, X, X2=None):
        if X2 is None:
            dL_dK = dL_dK + dL_dK.T
            X2 = X
        X_X2 = X[:, None, :] - X2[None, :, :]
        dK_dX = self.variances * (
            np.sign(X_X2) * np.square(X_X2) / 2
            + X2[None, :, :] * (self.interval[1] - self.interval[0])
            - (self.interval[1] * self.interval[1] - self.interval[0] * self.interval[0]) / 2
        )
        return np.einsum("nmq,nm->nq", dK_dX, dL_dK)

    def gradients_X_diag(self, dL_dKdiag, X):
        return (
            self.variances
            * dL_dKdiag[:, None]
            * (
                2.0 * X * (self.interval[1] - self.interval[0])
                - (self.interval[1] * self.interval[1] - self.interval[0] * self.interval[0])
            )
        )

    def input_sensitivity(self):
        return np.ones(self.input_dim) * self.variances
