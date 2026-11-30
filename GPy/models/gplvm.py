# Copyright (c) 2012-2014, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)


import numpy as np
from .. import kern
from ..core import GP, Param
from ..likelihoods import Gaussian


class GPLVM(GP):
    """
    Gaussian Process Latent Variable Model


    """

    def __init__(
        self, Y, input_dim, init="PCA", X=None, kernel=None, name="gplvm", Y_metadata=None, normalizer=False, rng=None
    ):
        """
        :param Y: observed data
        :type Y: np.ndarray
        :param input_dim: latent dimensionality
        :type input_dim: int
        :param init: initialisation method for the latent space
        :type init: 'PCA'|'random'
        :param normalizer:
          normalize the outputs Y.
          If normalizer is True, we will normalize using Standardize.
          If normalizer is False (the default), no normalization will be done.
        :type normalizer: bool
        """
        if X is None:
            from ..util.initialization import initialize_latent

            X, fracs = initialize_latent(init, input_dim, Y, rng=rng)
        else:
            fracs = np.ones(input_dim)
        if kernel is None:
            kernel = kern.RBF(input_dim, lengthscale=fracs, ARD=input_dim > 1) + kern.Bias(input_dim, np.exp(-2))

        likelihood = Gaussian()

        super(GPLVM, self).__init__(
            X, Y, kernel, likelihood, name="GPLVM", Y_metadata=Y_metadata, normalizer=normalizer
        )

        self.X = Param("latent_mean", X)
        self.link_parameter(self.X, index=0)

    def parameters_changed(self):
        super(GPLVM, self).parameters_changed()
        self.X.gradient = self.kern.gradients_X(self.grad_dict["dL_dK"], self.X, None)

    def to_dict(self, save_data=True):
        """
        Convert the GPLVM into a JSON-serializable dictionary.

        ``X`` is a latent model parameter and is always serialized; ``Y`` is
        omitted when ``save_data=False``.
        """
        input_dict = super(GPLVM, self).to_dict(save_data=save_data)
        input_dict["class"] = "GPy.models.GPLVM"
        input_dict["input_dim"] = int(self.X.shape[1])
        input_dict["X"] = np.asarray(self.X).tolist()
        return input_dict

    @staticmethod
    def _build_from_input_dict(input_dict, data=None):
        import GPy

        if input_dict.get("Y") is None:
            if data is None:
                raise ValueError("data (Y) must be provided when the serialized GPLVM has no Y")
            # Accept either Y directly or (X, Y) tuple for parity with GP.from_dict.
            Y = np.array(data[1]) if isinstance(data, tuple) and len(data) == 2 else np.array(data)
        else:
            Y = np.array(input_dict["Y"])
        X = np.array(input_dict["X"])
        input_dim = int(input_dict.get("input_dim", X.shape[1]))
        kernel = GPy.kern.Kern.from_dict(input_dict["kernel"])
        likelihood = GPy.likelihoods.likelihood.Likelihood.from_dict(input_dict["likelihood"])
        Y_metadata = input_dict.get("Y_metadata")
        if isinstance(Y_metadata, dict):
            Y_metadata = {k: np.array(Y_metadata[k]) for k in Y_metadata}
        normalizer = input_dict.get("normalizer")
        if normalizer is not None:
            normalizer = GPy.util.normalizer._Norm.from_dict(normalizer)
        m = GPLVM(
            Y,
            input_dim,
            X=X,
            kernel=kernel,
            name=input_dict.get("name", "gplvm"),
            Y_metadata=Y_metadata,
            normalizer=normalizer,
        )
        m.likelihood.variance[:] = likelihood.variance.values
        return m

    def save_model(self, output_filename, compress=True, save_data=True):
        self._save_model(output_filename, compress=compress, save_data=save_data)
