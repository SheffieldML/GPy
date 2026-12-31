# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np

from GPy.core.parameterization.transformations import Logexp

from ...core.parameterization import Param
from . import relu_ops
from .inner_product import InnerProduct


class ReLU(InnerProduct):
    """
    Rectified linear unit kernel: the covariance of a neural network with one infinitely wide
    layer of units :math:`\\max(0, w^\\top x + b)`. It is the counterpart of
    :class:`~GPy.kern.MLP`, which has sigmoidal units, and has the same parameters.

    .. math::

       k(x,y) = \\frac{\\sigma^2}{2\\pi} \\left(\\sqrt{P Q} \\sin\\theta + (\\pi - \\theta)\\, g\\right),
       \\qquad \\cos\\theta = \\frac{g}{\\sqrt{P Q}}

    where :math:`g = \\sigma_w^2 x^\\top y + \\sigma_b^2`, :math:`P = \\sigma_w^2 x^\\top x + \\sigma_b^2`
    and :math:`Q = \\sigma_w^2 y^\\top y + \\sigma_b^2`.

    This is the expectation of the product of two units under Gaussian weights. It is one
    half of the arc-cosine kernel of order 1 of Cho and Saul (2009), which has no such factor.
    A function drawn from it grows linearly far from the origin.

    The variance multiplies the other two parameters, so the three are not identified
    separately: fix one of them, or give it a prior, if their values matter.

    :param input_dim: the number of input dimensions
    :type input_dim: int
    :param variance: the variance :math:`\\sigma^2`
    :type variance: float
    :param weight_variance: the variances of the prior over input weights, :math:`\\sigma^2_w`
    :type weight_variance: array or list of the appropriate size (or float if there is only one weight variance parameter)
    :param bias_variance: the variance of the prior over the bias, :math:`\\sigma^2_b`
    :type bias_variance: float
    :param ARD: Auto Relevance Determination. If False, there is one weight variance, otherwise there is one per dimension.
    :type ARD: Boolean

    Reference: Cho, Y. and Saul, L. K. (2009), Kernel Methods for Deep Learning, NIPS 22.
    """

    _weights_name = "weight_variance"
    _variance_name = "variance"
    _bias_name = "bias_variance"
    _uses_norms = True

    def __init__(
        self, input_dim, variance=1.0, weight_variance=1.0, bias_variance=1.0, ARD=False, active_dims=None, name="relu"
    ):
        super().__init__(input_dim, active_dims, name)
        self.ARD = ARD
        if ARD:
            weight_variance = np.broadcast_to(np.asarray(weight_variance, dtype=float), (input_dim,)).copy()
        self.variance = Param("variance", variance, Logexp())
        self.weight_variance = Param("weight_variance", weight_variance, Logexp())
        self.bias_variance = Param("bias_variance", bias_variance, Logexp())
        self.link_parameters(self.variance, self.weight_variance, self.bias_variance)

    def _k(self, s, p, q):
        return relu_ops.relu_k(s, p, q, self.variance.values, self.bias_variance.values)

    def _k_diag(self, p):
        return relu_ops.relu_k_diag(p, self.variance.values, self.bias_variance.values)

    def _dk(self, s, p, q):
        return relu_ops.relu_dk(s, p, q, self.variance.values, self.bias_variance.values)

    def _contract(self, dL_dK, X, X2):
        _, p, q = self._products(X, X2)
        return relu_ops.relu_contract(dL_dK, self._partials(X, X2), p, q, self.bias_variance.values)

    def _contract_diag(self, dL_dKdiag, p):
        return relu_ops.relu_contract_diag(dL_dKdiag, self.variance.values)
