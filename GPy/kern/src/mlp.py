# Copyright (c) 2013, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from .kern import Kern
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp
import numpy as np
from GPy.core.parameterization.caching import Cache_this
from . import mlp_ops


class MLP(Kern):
    """

    Multi layer perceptron kernel (also known as arc sine kernel or neural network kernel)

    .. math::

          k(x,y) = \\sigma^{2}\\frac{2}{\\pi }  \\text{asin} \\left ( \\frac{ \\sigma_w^2 x^\\top y+\\sigma_b^2}{\\sqrt{\\sigma_w^2x^\\top x + \\sigma_b^2 + 1}\\sqrt{\\sigma_w^2 y^\\top y + \\sigma_b^2 +1}} \\right )


    :param input_dim: the number of input dimensions
    :type input_dim: int
    :param variance: the variance :math:`\\sigma^2`
    :type variance: float
    :param weight_variance: the vector of the variances of the prior over input weights in the neural network :math:`\\sigma^2_w`
    :type weight_variance: array or list of the appropriate size (or float if there is only one weight variance parameter)
    :param bias_variance: the variance of the prior over bias parameters :math:`\\sigma^2_b`
    :param ARD: Auto Relevance Determination. If equal to "False", the kernel is isotropic (ie. one weight variance parameter \\sigma^2_w), otherwise there is one weight variance parameter per dimension.
    :type ARD: Boolean
    :rtype: Kernpart object


    """

    def __init__(
        self, input_dim, variance=1.0, weight_variance=1.0, bias_variance=1.0, ARD=False, active_dims=None, name="mlp"
    ):
        super(MLP, self).__init__(input_dim, active_dims, name)
        self.variance = Param("variance", variance, Logexp())
        self.ARD = ARD
        if ARD:
            wv = np.empty((input_dim,))
            wv[:] = weight_variance
            weight_variance = wv
        self.weight_variance = Param("weight_variance", weight_variance, Logexp())
        self.bias_variance = Param("bias_variance", bias_variance, Logexp())
        self.link_parameters(self.variance, self.weight_variance, self.bias_variance)

    @Cache_this(limit=3, ignore_args=())
    def K(self, X, X2=None):
        return mlp_ops.mlp_K(X, self.variance.values, self.weight_variance.values, self.bias_variance.values, X2=X2)

    @Cache_this(limit=3, ignore_args=())
    def Kdiag(self, X):
        """Compute the diagonal of the covariance matrix for X."""
        return mlp_ops.mlp_kdiag(X, self.variance.values, self.weight_variance.values, self.bias_variance.values)

    def update_gradients_full(self, dL_dK, X, X2=None):
        """Derivative of the covariance with respect to the parameters."""
        dvar, dw, db = mlp_ops.mlp_gradients_params(
            dL_dK,
            X,
            X2,
            self.K(X, X2),
            self._partials(X, X2),
            self.variance.values,
            self.weight_variance.values,
            self.bias_variance.values,
            ARD=self.ARD,
        )
        self.variance.gradient = dvar
        self.weight_variance.gradient = dw
        self.bias_variance.gradient = db

    def update_gradients_diag(self, dL_dKdiag, X):
        dvar, dw, db = self._comp_grads_diag(dL_dKdiag, X)[:3]
        self.variance.gradient = dvar
        self.weight_variance.gradient = dw
        self.bias_variance.gradient = db

    def gradients_X(self, dL_dK, X, X2):
        """Derivative of the covariance matrix with respect to X"""
        return self._input_gradients(dL_dK, X, X2)[0]

    def gradients_X_X2(self, dL_dK, X, X2):
        """Derivative of the covariance matrix with respect to X"""
        return self._input_gradients(dL_dK, X, X2)

    def gradients_X_diag(self, dL_dKdiag, X):
        """Gradient of diagonal of covariance with respect to X"""
        return self._comp_grads_diag(dL_dKdiag, X)[3]

    @Cache_this(limit=3, ignore_args=())
    def _partials(self, X, X2=None):
        """The part of the gradients that does not depend on ``dL_dK``.

        Only this part is cached. The gradients themselves must not be, as ``dL_dK``
        can change while the inputs and the kernel do not.
        """
        return mlp_ops.mlp_partials(X, X2, self.variance.values, self.weight_variance.values, self.bias_variance.values)

    def _input_gradients(self, dL_dK, X, X2):
        return mlp_ops.mlp_gradients_X(dL_dK, X, X2, self._partials(X, X2), self.weight_variance.values)

    def _comp_grads_diag(self, dL_dKdiag, X):
        return mlp_ops.mlp_gradients_diag(
            dL_dKdiag,
            X,
            self.variance.values,
            self.weight_variance.values,
            self.bias_variance.values,
            ARD=self.ARD,
        )
