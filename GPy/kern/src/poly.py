# Copyright (c) 2014, James Hensman
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from .inner_product import InnerProduct
from . import linear_ops
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp


class Poly(InnerProduct):
    """
    Polynomial kernel
    """

    _weights_name = "scale"
    _variance_name = "variance"
    _bias_name = "bias"

    def __init__(self, input_dim, variance=1.0, scale=1.0, bias=1.0, order=3.0, active_dims=None, name="poly"):
        super(Poly, self).__init__(input_dim, active_dims, name)
        self.variance = Param("variance", variance, Logexp())
        self.scale = Param("scale", scale, Logexp())
        self.bias = Param("bias", bias, Logexp())

        self.link_parameters(self.variance, self.scale, self.bias)
        assert order >= 1, "The order of the polynomial has to be at least 1."
        self.order = order

    def _k(self, s, p, q):
        return linear_ops.poly_k(s, self.variance.values, self.bias.values, self.order)

    def _k_diag(self, p):
        return linear_ops.poly_k(p, self.variance.values, self.bias.values, self.order)

    def _dk(self, s, p, q):
        return linear_ops.poly_dk_ds(s, self.variance.values, self.bias.values, self.order)

    def _d2k(self, s, p, q):
        variance, bias = self.variance.values, self.bias.values
        ds = linear_ops.poly_dk_ds(s, variance, bias, self.order)
        return ds, linear_ops.poly_d2k_ds2(s, variance, bias, self.order), None, None, None

    def _contract(self, dL_dK, X, X2):
        return dL_dK * self._partials(X, X2), None, None

    def _contract_diag(self, dL_dKdiag, p):
        return dL_dKdiag * linear_ops.poly_dk_ds(p, self.variance.values, self.bias.values, self.order)
