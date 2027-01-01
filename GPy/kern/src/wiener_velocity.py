# Copyright (c) 2012, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from . import wiener_velocity_ops
from .kern import Kern
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp
import numpy as np


class WienerVelocity(Kern):
    """
    Wiener Velocity is a 1D kernel only.
    Negative times are treated as a separate (backwards!) motion.
    The Wiener velocity kernel corresponds to a once integrated Brownian motion kernel,
    as described in Solin: "Stochastic Differential Equation Methods for Spatio-Temporal Gaussian Process Regression", 2016.
        URL: http://urn.fi/URN:ISBN:978-952-60-6711-7

    :param input_dim: the number of input dimensions
    :type input_dim: int
    :param variance:
    :type variance: float
    """

    def __init__(self, input_dim=1, variance=1.0, active_dims=None, name="WienerVelocity", useGPU=False):
        assert input_dim == 1, "Wiener velocity in 1D only"
        super(WienerVelocity, self).__init__(input_dim, active_dims, name)

        self.variance = Param("variance", variance, Logexp())
        self.link_parameters(self.variance)

    def to_dict(self):
        input_dict = super(WienerVelocity, self)._save_to_input_dict()
        input_dict["class"] = "GPy.kern.WienerVelocity"
        input_dict["variance"] = self.variance.values.tolist()
        return input_dict

    @staticmethod
    def _build_from_input_dict(kernel_class, input_dict):
        input_dict.pop("useGPU", None)
        if "variance" in input_dict:
            input_dict["variance"] = float(np.asarray(input_dict["variance"]).squeeze())
        return WienerVelocity(**input_dict)

    def K(self, X, X2=None):
        return wiener_velocity_ops.wiener_velocity_K(X, self.variance.values, X2=X2)

    def Kdiag(self, X):
        return wiener_velocity_ops.wiener_velocity_kdiag(X, self.variance.values)

    def update_gradients_full(self, dL_dK, X, X2=None):
        self.variance.gradient = wiener_velocity_ops.wiener_velocity_gradient_variance(dL_dK, X, X2)

    def update_gradients_diag(self, dL_dKdiag, X):
        self.variance.gradient = wiener_velocity_ops.wiener_velocity_gradient_variance_diag(dL_dKdiag, X)

    def gradients_X(self, dL_dK, X, X2=None):
        return wiener_velocity_ops.wiener_velocity_gradients_X(dL_dK, X, X2, self.variance.values)

    def gradients_X_diag(self, dL_dKdiag, X):
        return wiener_velocity_ops.wiener_velocity_gradients_X_diag(dL_dKdiag, X, self.variance.values)
