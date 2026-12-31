# Copyright (c) 2013, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from .inner_product import InnerProduct
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp
import numpy as np
from . import mlp_ops


class MLP(InnerProduct):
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

    _weights_name = "weight_variance"
    _variance_name = "variance"
    _bias_name = "bias_variance"
    _uses_norms = True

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

    def _k(self, s, p, q):
        return mlp_ops.mlp_k(s, p, q, self.variance.values, self.bias_variance.values)

    def _k_diag(self, p):
        return mlp_ops.mlp_k_diag(p, self.variance.values, self.bias_variance.values)

    def _dk(self, s, p, q):
        return mlp_ops.mlp_dk_ds(s, p, q, self.variance.values, self.bias_variance.values)

    def _d2k(self, s, p, q):
        return mlp_ops.mlp_second_derivatives(s, p, q, self.variance.values, self.bias_variance.values)

    def _contract(self, dL_dK, X, X2):
        return mlp_ops.mlp_contract(dL_dK, self._partials(X, X2), *self._products(X, X2), self.bias_variance.values)

    def _contract_diag(self, dL_dKdiag, p):
        return mlp_ops.mlp_contract_diag(dL_dKdiag, p, self.variance.values, self.bias_variance.values)
