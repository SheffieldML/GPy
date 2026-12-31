# Copyright (c) 2012, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from .kern import Kern
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp
from . import brownian_ops


class Brownian(Kern):
    """
    Brownian motion in 1D only.

    Negative times are treated as a separate (backwards!) Brownian motion.

    :param input_dim: the number of input dimensions
    :type input_dim: int
    :param variance:
    :type variance: float
    """

    def __init__(self, input_dim=1, variance=1.0, active_dims=None, name="Brownian"):
        assert input_dim == 1, "Brownian motion in 1D only"
        super(Brownian, self).__init__(input_dim, active_dims, name)

        self.variance = Param("variance", variance, Logexp())
        self.link_parameters(self.variance)

    def to_dict(self):
        """
        Convert the object into a json serializable dictionary.
        Note: It uses the private method _save_to_input_dict of the parent.
        :return dict: json serializable dictionary containing the needed information to instantiate the object
        """

        input_dict = super(Brownian, self)._save_to_input_dict()
        input_dict["class"] = "GPy.kern.Brownian"
        input_dict["variance"] = self.variance.values.tolist()
        return input_dict

    @staticmethod
    def _build_from_input_dict(kernel_class, input_dict):
        input_dict.pop("useGPU", None)
        if "variance" not in input_dict:
            # to_dict() did not record the variance up to GPy 1.16. Using the default would change the predictions.
            raise ValueError(
                "This Brownian kernel was saved by a version of GPy that did not record its variance, "
                'so it cannot be restored. If you know the value, add "variance": [value] to the kernel\'s '
                "entry in the saved file; otherwise refit the model."
            )
        return Brownian(**input_dict)

    def K(self, X, X2=None):
        return brownian_ops.brownian_K(X, self.variance.values, X2=X2)

    def Kdiag(self, X):
        return brownian_ops.brownian_kdiag(X, self.variance.values)

    def update_gradients_full(self, dL_dK, X, X2=None):
        self.variance.gradient = brownian_ops.brownian_gradient_variance(dL_dK, X, X2)

    def update_gradients_diag(self, dL_dKdiag, X):
        self.variance.gradient = brownian_ops.brownian_gradient_variance_diag(dL_dKdiag, X)

    def gradients_X(self, dL_dK, X, X2=None):
        return brownian_ops.brownian_gradients_X(dL_dK, X, X2, self.variance.values)

    def gradients_X_diag(self, dL_dKdiag, X):
        return brownian_ops.brownian_gradients_X_diag(dL_dKdiag, X, self.variance.values)
