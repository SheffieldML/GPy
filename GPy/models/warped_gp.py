# Copyright (c) 2012, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np
from ..util.rng import as_rng

# from ..util.warping_functions import *
from ..core import GP
from ..core.gp import _as_data_array
from .. import likelihoods

# from GPy.util.warping_functions import TanhFunction
from ..util.warping_functions import TanhFunction
from GPy import kern


class WarpedGP(GP):
    """
    This defines a GP Regression model that applies a
    warping function to the output.
    """

    def __init__(self, X, Y, kernel=None, warping_function=None, warping_terms=3, normalizer=False, rng=None):
        rng_gen = as_rng(rng)
        if kernel is None:
            kernel = kern.RBF(X.shape[1])
        if warping_function is None:
            self.warping_function = TanhFunction(warping_terms)
            self.warping_params = rng_gen.standard_normal(size=(self.warping_function.n_terms * 3 + 1,)) * 1
        else:
            self.warping_function = warping_function
        likelihood = likelihoods.Gaussian()
        super(WarpedGP, self).__init__(X, Y.copy(), likelihood=likelihood, kernel=kernel, normalizer=normalizer)
        self.predict_in_warped_space = True
        self.link_parameter(self.warping_function)

    def to_dict(self, save_data=True):
        """
        Convert the object into a json serializable dictionary.

        :param boolean save_data: if true, it adds the training data self.X and self.Y to the dictionary
        :return dict: json serializable dictionary containing the needed information to instantiate the object
        """
        input_dict = super(WarpedGP, self).to_dict(save_data)
        input_dict["class"] = "GPy.models.WarpedGP"
        input_dict["warping_function"] = self.warping_function.to_dict()
        input_dict["predict_in_warped_space"] = self.predict_in_warped_space
        return input_dict

    @staticmethod
    def _build_from_input_dict(input_dict, data=None):
        from ..util.warping_functions import WarpingFunction

        warping_function = WarpingFunction.from_dict(input_dict.pop("warping_function"))
        predict_in_warped_space = input_dict.pop("predict_in_warped_space", True)
        input_dict = GP._format_input_dict(input_dict, data)
        m = WarpedGP(
            input_dict["X"],
            input_dict["Y"],
            kernel=input_dict["kernel"],
            warping_function=warping_function,
            normalizer=input_dict["normalizer"],
        )
        m.likelihood.variance[:] = input_dict["likelihood"].variance.values
        m.predict_in_warped_space = predict_in_warped_space
        return m

    @property
    def Y_untransformed(self):
        """
        The data before the warping: Y, standardized if there is a normalizer.
        """
        if self.normalizer is None:
            return np.array(self.Y)
        return np.array(self.normalizer.normalize(self.Y))

    def parameters_changed(self):
        """
        Notice that we update the warping function gradients here.
        """
        # A new array, because without a normalizer set_XY makes Y_normalized the same array as Y
        self.Y_normalized = _as_data_array(self.transform_data())
        super(WarpedGP, self).parameters_changed()
        Kiy = self.posterior.woodbury_vector.flatten()
        self.warping_function.update_grads(self.Y_untransformed, Kiy)

    def transform_data(self):
        return self.warping_function.f(self.Y_untransformed)

    def log_likelihood(self):
        """
        Notice we add the jacobian of the warping function here.
        """
        ll = GP.log_likelihood(self)
        jacobian = self.warping_function.fgrad_y(self.Y_untransformed)
        return ll + np.log(jacobian).sum()

    def plot_warping(self):
        self.warping_function.plot(self.Y_untransformed.min(), self.Y_untransformed.max())

    def _get_warped_term(self, mean, std, gh_samples, pred_init=None):
        arg1 = gh_samples.dot(std.T) * np.sqrt(2)
        arg2 = np.ones(shape=gh_samples.shape).dot(mean.T)
        return self.warping_function.f_inv(arg1 + arg2, y=pred_init)

    def _get_warped_mean(self, mean, std, pred_init=None, deg_gauss_hermite=20):
        """
        Calculate the warped mean by using Gauss-Hermite quadrature.
        """
        gh_samples, gh_weights = np.polynomial.hermite.hermgauss(deg_gauss_hermite)
        gh_samples = gh_samples[:, None]
        gh_weights = gh_weights[None, :]
        return gh_weights.dot(self._get_warped_term(mean, std, gh_samples)) / np.sqrt(np.pi)

    def _get_warped_variance(self, mean, std, pred_init=None, deg_gauss_hermite=20):
        """
        Calculate the warped variance by using Gauss-Hermite quadrature.
        """
        gh_samples, gh_weights = np.polynomial.hermite.hermgauss(deg_gauss_hermite)
        gh_samples = gh_samples[:, None]
        gh_weights = gh_weights[None, :]
        arg1 = gh_weights.dot(self._get_warped_term(mean, std, gh_samples, pred_init=pred_init) ** 2) / np.sqrt(np.pi)
        arg2 = self._get_warped_mean(mean, std, pred_init=pred_init, deg_gauss_hermite=deg_gauss_hermite)
        return arg1 - (arg2**2)

    def predict(
        self,
        Xnew,
        kern=None,
        pred_init=None,
        Y_metadata=None,
        median=False,
        deg_gauss_hermite=20,
        likelihood=None,
        include_likelihood=True,
    ):
        """
        Prediction results depend on:
        - The value of the self.predict_in_warped_space flag
        - The median flag passed as argument
        - The include_likelihood flag: without it there is no noise in the prediction, see predict_noiseless
        """
        # mu, var = GP._raw_predict(self, Xnew)
        # now push through likelihood
        # mean, var = self.likelihood.predictive_values(mu, var)

        mean, var = super(WarpedGP, self).predict(
            Xnew, kern=kern, full_cov=False, likelihood=likelihood, include_likelihood=include_likelihood
        )
        if self.normalizer is not None:
            # The warping is applied to the normalized Y, so the latent
            # moments have to be used as they are
            mean = self.normalizer.normalize(mean)
            var = var / self.normalizer.inverse_variance(np.ones(self.output_dim))

        if self.predict_in_warped_space:
            std = np.sqrt(var)
            if median:
                wmean = self.warping_function.f_inv(mean, y=pred_init)
            else:
                wmean = self._get_warped_mean(mean, std, pred_init=pred_init, deg_gauss_hermite=deg_gauss_hermite).T
            wvar = self._get_warped_variance(mean, std, pred_init=pred_init, deg_gauss_hermite=deg_gauss_hermite).T
            if self.normalizer is not None:
                wmean = self.normalizer.inverse_mean(wmean)
                wvar = self.normalizer.inverse_variance(wvar)
        else:
            wmean = mean
            wvar = var
        return wmean, wvar

    def predict_noiseless(self, Xnew, full_cov=False, Y_metadata=None, kern=None):
        """
        The mean and variance of the function without noise, on the same scale as :py:meth:`predict`.

        The noise is added before the inverse warping, so the mean is not the same as that of predict.
        ``full_cov=True`` is not available.
        """
        if full_cov:
            raise NotImplementedError("WarpedGP only predicts the variance at each point, use full_cov=False")
        return self.predict(Xnew, kern=kern, Y_metadata=Y_metadata, include_likelihood=False)

    def predict_quantiles(self, X, quantiles=(2.5, 97.5), Y_metadata=None, likelihood=None, kern=None):
        """
        Get the predictive quantiles around the prediction at X

        :param X: The points at which to make a prediction
        :type X: np.ndarray (Xnew x self.input_dim)
        :param quantiles: tuple of quantiles, default is (2.5, 97.5) which is the 95% interval
        :type quantiles: tuple
        :returns: list of quantiles for each X and predictive quantiles for interval combination
        :rtype: [np.ndarray (Xnew x self.input_dim), np.ndarray (Xnew x self.input_dim)]
        """
        qs = super(WarpedGP, self).predict_quantiles(
            X, quantiles, Y_metadata=Y_metadata, likelihood=likelihood, kern=kern
        )
        if self.normalizer is not None:
            qs = [self.normalizer.normalize(q) for q in qs]
        if self.predict_in_warped_space:
            return [self._unwarp(q) for q in qs]
        return qs
        # m, v = self._raw_predict(X,  full_cov=False)
        # if self.normalizer is not None:
        #    m, v = self.normalizer.inverse_mean(m), self.normalizer.inverse_variance(v)
        # a, b = self.likelihood.predictive_quantiles(m, v, quantiles, Y_metadata)
        # if not self.predict_in_warped_space:
        #    return [a, b]
        # new_a = self.warping_function.f_inv(a)
        # new_b = self.warping_function.f_inv(b)
        # return [new_a, new_b]

    def _unwarp(self, z):
        """
        Map latent values, outputs on the last axis, to the scale of Y.
        """
        y = self.warping_function.f_inv(z.reshape(-1, self.output_dim)).reshape(z.shape)
        if self.normalizer is not None:
            y = self.normalizer.inverse_mean(y)
        return y

    def _samples_to_output_scale(self, samples):
        """
        Map samples (N x D x size) from the scale of the GP methods to that of predict.
        """
        samples = np.moveaxis(samples, 1, -1)  # the outputs on the last axis
        if self.normalizer is not None:
            samples = self.normalizer.normalize(samples)
        if self.predict_in_warped_space:
            samples = self._unwarp(samples)
        return np.moveaxis(samples, -1, 1)

    def posterior_samples_f(self, X, size=10, rng=None, **predict_kwargs):
        """
        Samples of the function without noise at the points X, on the same scale as
        :py:meth:`predict_noiseless`. See :py:meth:`~GPy.core.gp.GP.posterior_samples_f`.
        """
        samples = super(WarpedGP, self).posterior_samples_f(X, size, rng=rng, **predict_kwargs)
        return self._samples_to_output_scale(samples)

    def posterior_samples(self, X, size=10, Y_metadata=None, likelihood=None, rng=None, **predict_kwargs):
        """
        Samples the posterior GP at the points X, on the same scale as
        :py:meth:`predict`. See :py:meth:`~GPy.core.gp.GP.posterior_samples`.
        """
        rng = None if rng is None else as_rng(rng)
        # The noise is added before the inverse warping
        samples = super(WarpedGP, self).posterior_samples_f(X, size, rng=rng, **predict_kwargs)
        samples = self._add_likelihood_to_samples(samples, Y_metadata, likelihood, rng)
        return self._samples_to_output_scale(samples)

    def log_predictive_density(self, x_test, y_test, Y_metadata=None):
        """
        Calculation of the log predictive density. Notice we add
        the jacobian of the warping function here.

        .. math:
            p(y_{*}|D) = p(y_{*}|f_{*})p(f_{*}|\\mu_{*}\\sigma^{2}_{*})

        :param x_test: test locations (x_{*})
        :type x_test: (Nx1) array
        :param y_test: test observations (y_{*})
        :type y_test: (Nx1) array
        :param Y_metadata: metadata associated with the test points
        """
        mu_star, var_star = self._raw_predict(x_test)
        fy, log_jacobian = self._warp_test_data(y_test)
        lpd = self.likelihood.log_predictive_density(fy, mu_star, var_star, Y_metadata=Y_metadata)
        return lpd + log_jacobian

    def log_predictive_density_sampling(self, x_test, y_test, Y_metadata=None, num_samples=1000):
        """
        Calculation of the log predictive density by sampling, with the jacobian of the warping function.
        See :py:meth:`~GPy.core.gp.GP.log_predictive_density_sampling`.
        """
        mu_star, var_star = self._raw_predict(x_test)
        fy, log_jacobian = self._warp_test_data(y_test)
        lpd = self.likelihood.log_predictive_density_sampling(
            fy, mu_star, var_star, Y_metadata=Y_metadata, num_samples=num_samples
        )
        return lpd + log_jacobian

    def _warp_test_data(self, y_test):
        """
        The latent values of y_test, and the log of their derivative with respect to y_test.
        """
        log_jacobian = 0.0
        if self.normalizer is not None:
            y_test = self.normalizer.normalize(y_test)
            log_jacobian = self._normalizer_log_jacobian()
        return self.warping_function.f(y_test), np.log(self.warping_function.fgrad_y(y_test)) + log_jacobian


if __name__ == "__main__":
    X = np.random.randn(100, 1)
    Y = np.sin(X) + np.random.randn(100, 1) * 0.05

    m = WarpedGP(X, Y)
