# Copyright (c) 2015, Thomas Hornung
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from .kern import Kern
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp
from . import spline_ops


class Spline(Kern):
    """
    Linear spline kernel. You need to specify 2 parameters: the variance and c.
    The variance is defined in powers of 10. Thus specifying -2 means 10^-2.
    The parameter c allows to define the stiffness of the spline fit. A very stiff
    spline equals linear regression.
    See https://www.youtube.com/watch?v=50Vgw11qn0o starting at minute 1:17:28
    Lit: Wahba, 1990
    """

    def __init__(self, input_dim, variance=1.0, c=1.0, active_dims=None, name="spline"):
        super(Spline, self).__init__(input_dim, active_dims, name)
        self.variance = Param("variance", variance, Logexp())
        self.c = Param("c", c)
        self.link_parameters(self.variance, self.c)

    def K(self, X, X2=None):
        return spline_ops.spline_K(X, self.variance.values, self.c.values, X2=X2)

    def Kdiag(self, X):
        return spline_ops.spline_kdiag(X, self.variance.values, self.c.values)

    def update_gradients_full(self, dL_dK, X, X2=None):
        self.variance.gradient, self.c.gradient = spline_ops.spline_gradients_params(
            dL_dK, X, X2, self.variance.values, self.c.values
        )

    def update_gradients_diag(self, dL_dKdiag, X):
        self.variance.gradient, self.c.gradient = spline_ops.spline_gradients_params_diag(
            dL_dKdiag, X, self.variance.values, self.c.values
        )

    def gradients_X(self, dL_dK, X, X2=None):
        return spline_ops.spline_gradients_X(dL_dK, X, X2, self.variance.values, self.c.values)

    def gradients_X_diag(self, dL_dKdiag, X):
        return spline_ops.spline_gradients_X_diag(dL_dKdiag, X, self.variance.values, self.c.values)
