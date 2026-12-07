# Copyright (c) 2014, Max Zwiessele
# Licensed under the BSD 3-clause license (see LICENSE.txt)

"""
The test cases for various inference algorithms
"""

import copy
import pickle
import warnings

import numpy as np
import pytest
import GPy

# np.seterr(invalid='raise')


class TestInferenceXCase:
    def get_data(self):
        np.random.seed(1111)
        Ylist = GPy.examples.dimensionality_reduction._simulate_matern(5, 1, 1, 10, 3, False)[0]
        return Ylist[0]

    def test_inferenceX_BGPLVM_Linear(self):
        Ys = self.get_data()
        m = GPy.models.BayesianGPLVM(Ys, 3, kernel=GPy.kern.Linear(3, ARD=True))
        m.optimize()
        x, mi = m.infer_newX(m.Y, optimize=True)
        np.testing.assert_array_almost_equal(m.X.mean, mi.X.mean, decimal=2)
        np.testing.assert_array_almost_equal(m.X.variance, mi.X.variance, decimal=2)

    def test_inferenceX_BGPLVM_RBF(self):
        Ys = self.get_data()
        m = GPy.models.BayesianGPLVM(Ys, 3, kernel=GPy.kern.RBF(3, ARD=True))
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.optimize()
        _x, mi = m.infer_newX(m.Y, optimize=True)
        np.testing.assert_array_almost_equal(m.X.mean, mi.X.mean, decimal=2)
        np.testing.assert_array_almost_equal(m.X.variance, mi.X.variance, decimal=2)

    def test_inferenceX_GPLVM_Linear(self):
        Ys = self.get_data()
        m = GPy.models.GPLVM(Ys, 3, kernel=GPy.kern.Linear(3, ARD=True))
        m.optimize()
        _x, mi = m.infer_newX(m.Y, optimize=True)
        np.testing.assert_array_almost_equal(m.X, mi.X, decimal=2)

    def test_inferenceX_GPLVM_RBF(self):
        Ys = self.get_data()
        m = GPy.models.GPLVM(Ys, 3, kernel=GPy.kern.RBF(3, ARD=True))
        m.optimize()
        _x, mi = m.infer_newX(m.Y, optimize=True)
        np.testing.assert_array_almost_equal(m.X, mi.X, decimal=2)


class TestInferenceGPEP:
    def get_data(self):
        np.random.seed(1)
        k = GPy.kern.RBF(1, variance=7.0, lengthscale=0.2)
        X = np.random.rand(200, 1)
        f = np.random.multivariate_normal(np.zeros(200), k.K(X) + 1e-5 * np.eye(X.shape[0]))
        lik = GPy.likelihoods.Bernoulli()
        _p = lik.gp_link.transf(f)  # squash the latent function
        Y = lik.samples(f).reshape(-1, 1)
        return X, Y

    def get_noisy_data(self):
        np.random.seed(1)
        X = np.random.rand(100, 1)
        self.real_std = 0.1
        noise = np.random.randn(*X[:, 0].shape) * self.real_std
        Y = (np.sin(X[:, 0] * 2 * np.pi) + noise)[:, None]
        self.f = np.random.rand(X.shape[0], 1)
        Y_extra_noisy = Y.copy()
        Y_extra_noisy[50] += 4.0
        # Y_extra_noisy[80:83] -= 2.
        return X, Y, Y_extra_noisy

    def test_inference_EP(self):
        from GPy.core.parameterization import ObsAr

        X, Y = self.get_data()
        lik = GPy.likelihoods.Bernoulli()
        k = GPy.kern.RBF(1, variance=7.0, lengthscale=0.2)
        inf = GPy.inference.latent_function_inference.expectation_propagation.EP(max_iters=30, delta=0.5)
        self.model = GPy.core.GP(X=X, Y=Y, kernel=k, inference_method=inf, likelihood=lik)
        K = self.model.kern.K(X)
        mean_prior = np.zeros(K.shape[0])
        (
            post_params,
            ga_approx,
            cav_params,
            log_Z_tilde,
        ) = self.model.inference_method.expectation_propagation(mean_prior, K, ObsAr(Y), lik, None)

        mu_tilde = ga_approx.v / ga_approx.tau.astype(float)
        p, m, d = self.model.inference_method._inference(
            Y,
            mean_prior,
            K,
            ga_approx,
            cav_params,
            lik,
            Y_metadata=None,
            Z_tilde=log_Z_tilde,
        )
        p0, m0, d0 = super(GPy.inference.latent_function_inference.expectation_propagation.EP, inf).inference(
            k,
            X,
            lik,
            mu_tilde[:, None],
            mean_function=None,
            variance=1.0 / ga_approx.tau,
            K=K,
            Z_tilde=log_Z_tilde
            + np.sum(-0.5 * np.log(ga_approx.tau) + 0.5 * (ga_approx.v * ga_approx.v * 1.0 / ga_approx.tau)),
        )

        assert (
            np.sum(
                np.array(
                    [
                        m - m0,
                        np.sum(d["dL_dK"] - d0["dL_dK"]),
                        np.sum(d["dL_dthetaL"] - d0["dL_dthetaL"]),
                        np.sum(d["dL_dm"] - d0["dL_dm"]),
                        np.sum(p._woodbury_vector - p0._woodbury_vector),
                        np.sum(p.woodbury_inv - p0.woodbury_inv),
                    ]
                )
            )
            < 1e6
        )

    def test_pickle_copy_EP(self):
        """Pickling and deep-copying a classification model employing EP"""

        # Dummy binary classification dataset
        X = np.array([0, 1, 2, 3]).reshape(-1, 1)
        Y = np.array([0, 0, 1, 1]).reshape(-1, 1)

        # Some classification model
        inf = GPy.inference.latent_function_inference.expectation_propagation.EP(max_iters=30, delta=0.5)
        m = GPy.core.GP(
            X=X,
            Y=Y,
            kernel=GPy.kern.RBF(input_dim=1, variance=1.0, lengthscale=1.0),
            inference_method=inf,
            likelihood=GPy.likelihoods.Bernoulli(),
            mean_function=None,
        )
        m.optimize()

        m_pickled = pickle.dumps(m)
        assert pickle.loads(m_pickled) is not None

        assert copy.deepcopy(m) is not None

    # NOTE: adding a test like above for parameterized likelihood- the above test is
    # only for probit likelihood which does not have any tunable hyperparameter which is why
    # the term in dictionary of gradients: dL_dthetaL will always be zero. So here we repeat tests for
    # student-t likelihood and heterodescastic gaussian noise case. This test simply checks if the posterior
    # and gradients of log marginal are roughly the same for inference through EP and exact gaussian inference using
    # the gaussian approximation for the individual likelihood site terms. For probit likelihood, it is possible to
    # calculate moments analytically, but for other likelihoods, we will need to use numerical quadrature techniques,
    # and it is possible that any error might creep up because of quadrature implementation.
    def test_inference_EP_non_classification(self):
        from GPy.core.parameterization import ObsAr

        X, _Y, Y_extra_noisy = self.get_noisy_data()
        deg_freedom = 5.0
        init_noise_var = 0.08
        lik_studentT = GPy.likelihoods.StudentT(deg_free=deg_freedom, sigma2=init_noise_var)
        # like_gaussian_noise = GPy.likelihoods.MixedNoise()
        k = GPy.kern.RBF(1, variance=2.0, lengthscale=1.1)
        ep_inf_alt = GPy.inference.latent_function_inference.expectation_propagation.EP(max_iters=4, delta=0.5)
        # ep_inf_nested = GPy.inference.latent_function_inference.expectation_propagation.EP(ep_mode='nested', max_iters=100, delta=0.5)
        m = GPy.core.GP(
            X=X,
            Y=Y_extra_noisy,
            kernel=k,
            likelihood=lik_studentT,
            inference_method=ep_inf_alt,
        )
        K = m.kern.K(X)
        mean_prior = np.zeros(K.shape[0])
        (
            post_params,
            ga_approx,
            cav_params,
            log_Z_tilde,
        ) = m.inference_method.expectation_propagation(mean_prior, K, ObsAr(Y_extra_noisy), lik_studentT, None)

        mu_tilde = ga_approx.v / ga_approx.tau.astype(float)
        p, m, d = m.inference_method._inference(
            Y_extra_noisy,
            mean_prior,
            K,
            ga_approx,
            cav_params,
            lik_studentT,
            Y_metadata=None,
            Z_tilde=log_Z_tilde,
        )
        p0, m0, d0 = super(
            GPy.inference.latent_function_inference.expectation_propagation.EP,
            ep_inf_alt,
        ).inference(
            k,
            X,
            lik_studentT,
            mu_tilde[:, None],
            mean_function=None,
            variance=1.0 / ga_approx.tau,
            K=K,
            Z_tilde=log_Z_tilde
            + np.sum(-0.5 * np.log(ga_approx.tau) + 0.5 * (ga_approx.v * ga_approx.v * 1.0 / ga_approx.tau)),
        )

        assert (
            np.sum(
                np.array(
                    [
                        m - m0,
                        np.sum(d["dL_dK"] - d0["dL_dK"]),
                        np.sum(d["dL_dthetaL"] - d0["dL_dthetaL"]),
                        np.sum(d["dL_dm"] - d0["dL_dm"]),
                        np.sum(p._woodbury_vector - p0._woodbury_vector),
                        np.sum(p.woodbury_inv - p0.woodbury_inv),
                    ]
                )
            )
            < 1e6
        )


class TestVarDtc:
    def test_var_dtc_inference_with_mean(self):
        """Check dL_dm in var_dtc is calculated correctly"""
        np.random.seed(1)
        x = np.linspace(0.0, 2 * np.pi, 100)[:, None]
        y = -np.cos(x) + np.random.randn(*x.shape) * 0.3 + 1
        m = GPy.models.SparseGPRegression(x, y, mean_function=GPy.mappings.Linear(input_dim=1, output_dim=1))
        assert m.checkgrad()


def _gp_regression_with_hyperpriors():
    np.random.seed(1)
    x = np.linspace(0.0, 2 * np.pi, 100)[:, None]
    y = -np.cos(x) + np.random.randn(*x.shape) * 0.3 + 1

    m = GPy.models.GPRegression(x, y)
    m.kern.lengthscale.set_prior(GPy.priors.Gamma.from_EV(1.0, 10.0))
    m.kern.variance.set_prior(GPy.priors.Gamma.from_EV(1.0, 10.0))
    m.likelihood.variance.set_prior(GPy.priors.Gamma.from_EV(1.0, 10.0))
    return m


def _gp_regression_without_priors():
    np.random.seed(1)
    x = np.linspace(0.0, 2 * np.pi, 20)[:, None]
    y = -np.cos(x) + np.random.randn(*x.shape) * 0.3 + 1
    return GPy.models.GPRegression(x, y)


class TestHMCSampler:
    def test_sampling(self):
        m = _gp_regression_with_hyperpriors()
        hmc = GPy.inference.mcmc.HMC(m, stepsize=1e-2)
        _s = hmc.sample(num_samples=3)

    def test_default_warns_without_priors_and_still_samples(self):
        # CIP-001B: 1.16 default is warn-and-continue (1.15-compatible).
        m = _gp_regression_without_priors()
        with pytest.warns(FutureWarning, match="Missing priors|1\\.20"):
            hmc = GPy.inference.mcmc.HMC(m, stepsize=1e-2)
        with pytest.warns(FutureWarning, match="Missing priors|1\\.20"):
            _s = hmc.sample(num_samples=2)

    def test_require_priors_true_raises_without_priors(self):
        m = _gp_regression_without_priors()
        with pytest.raises(ValueError, match="Jacobian|prior"):
            GPy.inference.mcmc.HMC(m, stepsize=1e-2, require_priors=True)

    def test_partial_kern_priors_warn_and_name_noise(self):
        # Emukit / Fabolas pattern: kern prior only, noise still free.
        m = _gp_regression_without_priors()
        m.kern.set_prior(GPy.priors.Uniform(0, 5))
        with pytest.warns(FutureWarning, match="Gaussian_noise|Missing priors"):
            GPy.inference.mcmc.HMC(m, stepsize=1e-2)
        with pytest.raises(ValueError, match="Gaussian_noise"):
            GPy.inference.mcmc.HMC(m, stepsize=1e-2, require_priors=True)

    def test_kern_priors_with_fixed_noise_samples_quietly(self):
        # Emukit hyperparameter-integration notebook recipe.
        m = _gp_regression_without_priors()
        m.kern.set_prior(GPy.priors.Uniform(0, 5))
        m.likelihood.variance.constrain_fixed(0.001)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            hmc = GPy.inference.mcmc.HMC(m, stepsize=1e-2)
            _s = hmc.sample(num_samples=2)
        assert not any(issubclass(w.category, FutureWarning) for w in caught)

    def test_require_priors_false_allows_sampling_without_priors(self):
        m = _gp_regression_without_priors()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            hmc = GPy.inference.mcmc.HMC(m, stepsize=1e-2, require_priors=False)
            _s = hmc.sample(num_samples=2)
        assert not any(issubclass(w.category, FutureWarning) for w in caught)


class TestMCMCSampler:
    def test_sampling(self):
        m = _gp_regression_with_hyperpriors()
        mcmc = GPy.inference.mcmc.Metropolis_Hastings(m)
        mcmc.sample(Ntotal=100, Nburn=10)

    def test_default_warns_without_priors(self):
        m = _gp_regression_without_priors()
        with pytest.warns(FutureWarning, match="Missing priors|1\\.20"):
            GPy.inference.mcmc.Metropolis_Hastings(m)

    def test_require_priors_true_raises_without_priors(self):
        m = _gp_regression_without_priors()
        with pytest.raises(ValueError, match="prior"):
            GPy.inference.mcmc.Metropolis_Hastings(m, require_priors=True)

    def test_partial_kern_priors_warn_and_name_noise(self):
        m = _gp_regression_without_priors()
        m.kern.set_prior(GPy.priors.Uniform(0, 5))
        with pytest.warns(FutureWarning, match="Gaussian_noise|Missing priors"):
            GPy.inference.mcmc.Metropolis_Hastings(m)
        with pytest.raises(ValueError, match="Gaussian_noise"):
            GPy.inference.mcmc.Metropolis_Hastings(m, require_priors=True)

    def test_require_priors_false_silent(self):
        m = _gp_regression_without_priors()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            GPy.inference.mcmc.Metropolis_Hastings(m, require_priors=False)
        assert not any(issubclass(w.category, FutureWarning) for w in caught)
