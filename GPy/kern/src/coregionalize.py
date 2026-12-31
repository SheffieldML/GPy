# Copyright (c) 2012, James Hensman and Ricardo Andrade
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from .kern import Kern
import numpy as np
from ...util.rng import as_rng
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp
from . import coregionalize_ops

# CIP-000E Phase 2: Cython extensions removed.
use_coregionalize_cython = False
coregionalize_cython = None


class Coregionalize(Kern):
    """
    Covariance function for intrinsic/linear coregionalization models

    This covariance has the form:

    .. math::
       \\mathbf{B} = \\mathbf{W}\\mathbf{W}^\\intercal + \\mathrm{diag}(kappa)

    An intrinsic/linear coregionalization covariance function of the form:

    .. math::
       k_2(x, y)=\\mathbf{B} k(x, y)

    it is obtained as the tensor product between a covariance function
    k(x, y) and B.

    :param output_dim: number of outputs to coregionalize
    :type output_dim: int
    :param rank: number of columns of the W matrix (this parameter is ignored if parameter W is not None)
    :type rank: int
    :param W: a low rank matrix that determines the correlations between the different outputs, together with kappa it forms the coregionalization matrix B
    :type W: numpy array of dimensionality (num_outpus, W_columns)
    :param kappa: a vector which allows the outputs to behave independently
    :type kappa: numpy array of dimensionality  (output_dim, )

    .. note: see coregionalization examples in GPy.examples.regression for some usage.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        rank=1,
        W=None,
        kappa=None,
        active_dims=None,
        name="coregion",
        rng=None,
    ):
        rng_gen = as_rng(rng)
        super(Coregionalize, self).__init__(input_dim, active_dims, name=name)
        self.output_dim = output_dim
        self.rank = rank
        if self.rank > output_dim:
            print("Warning: Unusual choice of rank, it should normally be less than the output_dim.")
        if W is None:
            W = 0.5 * rng_gen.standard_normal(size=(self.output_dim, self.rank)) / np.sqrt(self.rank)
        else:
            assert W.shape == (self.output_dim, self.rank)
        self.W = Param("W", W)
        if kappa is None:
            kappa = 0.5 * np.ones(self.output_dim)
        else:
            assert kappa.shape == (self.output_dim,)
        self.kappa = Param("kappa", kappa, Logexp())
        self.link_parameters(self.W, self.kappa)

    def parameters_changed(self):
        self.B = np.dot(self.W, self.W.T) + np.diag(self.kappa)

    def K(self, X, X2=None):
        if use_coregionalize_cython:
            return self._K_cython(X, X2)
        else:
            return self._K_numpy(X, X2)

    def _K_numpy(self, X, X2=None):
        index = np.asarray(X, dtype=int)
        if X2 is None:
            return self.B[index, index.T]
        else:
            index2 = np.asarray(X2, dtype=int)
            return self.B[index, index2.T]

    def _K_cython(self, X, X2=None):
        raise ImportError("coregionalize_cython removed in CIP-000E Phase 2")

    def Kdiag(self, X):
        return np.diag(self.B)[np.asarray(X, dtype=int).flatten()]

    def update_gradients_full(self, dL_dK, X, X2=None):
        index = np.asarray(X, dtype=int)
        index2 = index if X2 is None else np.asarray(X2, dtype=int)

        # CIP-000E Option C: one-hot BLAS reduce is the default.
        # Cython / nested-loop paths remain for soak and parity tests.
        dL_dK_small = self._gradient_reduce_blas(dL_dK, index, index2)

        dkappa = np.diag(dL_dK_small).copy()
        dL_dK_small += dL_dK_small.T
        dW = (self.W[:, None, :] * dL_dK_small[:, :, None]).sum(0)

        self.W.gradient = dW
        self.kappa.gradient = dkappa

    def _gradient_reduce_numpy(self, dL_dK, index, index2):
        """Historical nested Python loops (slow CIP baseline)."""
        index, index2 = index[:, 0], index2[:, 0]
        dL_dK_small = np.zeros_like(self.B)
        for i in range(self.output_dim):
            tmp1 = dL_dK[index == i]
            for j in range(self.output_dim):
                dL_dK_small[j, i] = tmp1[:, index2 == j].sum()
        return dL_dK_small

    def _check_index_range(self, index, index2):
        """Value checks that the ops layer does not make (CIP-0016 rule R3).

        A negative index wraps silently in NumPy and clamps silently under JAX,
        so this runs before any ops call.
        """
        D = self.output_dim
        if index.min(initial=0) < 0 or index.max(initial=0) >= D:
            raise ValueError("index values out of range for output_dim")
        if index2.min(initial=0) < 0 or index2.max(initial=0) >= D:
            raise ValueError("index2 values out of range for output_dim")

    def _gradient_reduce_blas(self, dL_dK, index, index2):
        """CIP-000E default: one-hot ``(O.T @ dL @ O2).T``."""
        index, index2 = index[:, 0].astype(int), index2[:, 0].astype(int)
        self._check_index_range(index, index2)
        return coregionalize_ops.gradient_reduce(dL_dK, index, index2, self.output_dim)

    def _gradient_reduce_cython(self, dL_dK, index, index2):
        raise ImportError("coregionalize_cython removed in CIP-000E Phase 2")

    def update_gradients_diag(self, dL_dKdiag, X):
        index = np.asarray(X, dtype=int).flatten()
        dL_dKdiag_small = np.array([dL_dKdiag[index == i].sum() for i in range(self.output_dim)])
        self.W.gradient = 2.0 * self.W * dL_dKdiag_small[:, None]
        self.kappa.gradient = dL_dKdiag_small

    def gradients_X(self, dL_dK, X, X2=None):
        return np.zeros(X.shape)

    def gradients_X_diag(self, dL_dKdiag, X):
        return np.zeros(X.shape)

    # The input is an index, so there is nothing to differentiate.

    def gradients_XX(self, dL_dK, X, X2=None):
        return np.zeros((X.shape[0], X.shape[0] if X2 is None else X2.shape[0], X.shape[1], X.shape[1]))

    def gradients_XX_diag(self, dL_dKdiag, X):
        return np.zeros((X.shape[0], X.shape[1], X.shape[1]))

    def to_dict(self):
        """
        Convert the object into a json serializable dictionary.

        Note: It uses the private method _save_to_input_dict of the parent.

        :return dict: json serializable dictionary containing the needed information to instantiate the object
        """

        input_dict = super(Coregionalize, self)._save_to_input_dict()
        input_dict["class"] = "GPy.kern.Coregionalize"
        # W and kappa must be serializable
        input_dict["W"] = self.W.values.tolist()
        input_dict["kappa"] = self.kappa.values.tolist()
        input_dict["output_dim"] = self.output_dim
        input_dict["rank"] = int(self.rank)
        return input_dict

    @staticmethod
    def _build_from_input_dict(kernel_class, input_dict):
        input_dict.pop("useGPU", None)
        # W and kappa must be converted back to numpy arrays
        input_dict["W"] = np.array(input_dict["W"])
        input_dict["kappa"] = np.array(input_dict["kappa"])
        return Coregionalize(**input_dict)
