# Copyright (c) 2014, James Hensman
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from .kern import Kern
from . import linear_ops
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp


class Poly(Kern):
    """
    Polynomial kernel
    """

    def __init__(self, input_dim, variance=1.0, scale=1.0, bias=1.0, order=3.0, active_dims=None, name="poly"):
        super(Poly, self).__init__(input_dim, active_dims, name)
        self.variance = Param("variance", variance, Logexp())
        self.scale = Param("scale", scale, Logexp())
        self.bias = Param("bias", bias, Logexp())

        self.link_parameters(self.variance, self.scale, self.bias)
        assert order >= 1, "The order of the polynomial has to be at least 1."
        self.order = order

    def K(self, X, X2=None):
        return linear_ops.poly_K(X, self.variance.values, self.scale.values, self.bias.values, self.order, X2=X2)

    def Kdiag(self, X):
        return linear_ops.poly_kdiag(X, self.variance.values, self.scale.values, self.bias.values, self.order)

    def update_gradients_full(self, dL_dK, X, X2=None):
        d_variance, d_scale, d_bias = linear_ops.poly_gradients_params(
            dL_dK, X, X2, self.variance.values, self.scale.values, self.bias.values, self.order
        )
        self.scale.gradient = d_scale
        self.bias.gradient = d_bias
        self.variance.gradient = d_variance

    def update_gradients_diag(self, dL_dKdiag, X):
        d_variance, d_scale, d_bias = linear_ops.poly_gradients_params_diag(
            dL_dKdiag, X, self.variance.values, self.scale.values, self.bias.values, self.order
        )
        self.variance.gradient = d_variance
        self.scale.gradient = d_scale
        self.bias.gradient = d_bias

    def gradients_X(self, dL_dK, X, X2=None):
        return linear_ops.poly_gradients_X(
            dL_dK, X, X2, self.variance.values, self.scale.values, self.bias.values, self.order
        )

    def gradients_X_diag(self, dL_dKdiag, X):
        return linear_ops.poly_gradients_X_diag(
            dL_dKdiag, X, self.variance.values, self.scale.values, self.bias.values, self.order
        )
