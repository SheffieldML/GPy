# Copyright (c) 2012, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
import pytest
import numpy as np
import GPy
from functools import reduce

try:
    import autograd
except ImportError:
    autograd = None


class TestMisc:
    def setup_method(self):
        self.N = 20
        self.N_new = 50
        self.D = 1
        self.X = np.random.uniform(-3.0, 3.0, (self.N, 1))
        self.Y = np.sin(self.X) + np.random.randn(self.N, self.D) * 0.05
        self.X_new = np.random.uniform(-3.0, 3.0, (self.N_new, 1))

    def test_setXY(self):
        self.setup_method()
        m = GPy.models.GPRegression(self.X, self.Y)
        m.set_XY(
            np.vstack([self.X, np.random.rand(1, self.X.shape[1])]),
            np.vstack([self.Y, np.random.rand(1, self.Y.shape[1])]),
        )
        m._trigger_params_changed()
        assert m.checkgrad()
        m.predict(m.X)

    @pytest.mark.skip("numpy.linalg.LinAlgError: no not positive definite, even with jitter")  # TODO: fix
    def test_raw_predict_numerical_stability(self):
        """
        Test whether the predicted variance of normal GP goes negative under numerical unstable situation.
        Thanks simbartonels@github for reporting the bug and providing the following example.
        """
        self.setup_method()

        # set seed for reproducability
        np.random.seed(3)

        # Definition of the Branin test function
        def branin(X):
            y = (X[:, 1] - 5.1 / (4 * np.pi**2) * X[:, 0] ** 2 + 5 * X[:, 0] / np.pi - 6) ** 2
            y += 10 * (1 - 1 / (8 * np.pi)) * np.cos(X[:, 0]) + 10
            return y

        # Training set defined as a 5*5 grid:
        xg1 = np.linspace(-5, 10, 5)
        xg2 = np.linspace(0, 15, 5)
        X = np.zeros((xg1.size * xg2.size, 2))
        for i, x1 in enumerate(xg1):
            for j, x2 in enumerate(xg2):
                X[i + xg1.size * j, :] = [x1, x2]
        Y = branin(X)[:, None]
        # Fit a GP
        # Create an exponentiated quadratic plus bias covariance function
        k = GPy.kern.RBF(input_dim=2, ARD=True)
        # Build a GP model
        m = GPy.models.GPRegression(X, Y, k)
        # fix the noise variance
        m.likelihood.variance.fix(1e-5)
        # Randomize the model and optimize
        m.randomize()
        m.optimize()
        # Compute the mean of model prediction on 1e5 Monte Carlo samples
        Xp = np.random.uniform(size=(int(1e5), 2))
        Xp[:, 0] = Xp[:, 0] * 15 - 5
        Xp[:, 1] = Xp[:, 1] * 15
        _, var = m.predict(Xp)
        assert np.all(var >= 0.0)

    def test_raw_predict(self):
        self.setup_method()
        k = GPy.kern.RBF(1)
        m = GPy.models.GPRegression(self.X, self.Y, kernel=k)
        m.randomize()
        m.likelihood.variance = 0.5
        Kinv = np.linalg.pinv(k.K(self.X) + np.eye(self.N) * m.likelihood.variance)
        K_hat = k.K(self.X_new) - k.K(self.X_new, self.X).dot(Kinv).dot(k.K(self.X, self.X_new))
        mu_hat = k.K(self.X_new, self.X).dot(Kinv).dot(m.Y_normalized)

        mu, covar = m.predict_noiseless(self.X_new, full_cov=True)
        assert mu.shape == (self.N_new, self.D)
        assert covar.shape == (self.N_new, self.N_new)
        np.testing.assert_almost_equal(K_hat, covar)
        np.testing.assert_almost_equal(mu_hat, mu)

        mu, var = m.predict_noiseless(self.X_new)
        assert mu.shape == (self.N_new, self.D)
        assert var.shape == (self.N_new, 1)
        np.testing.assert_almost_equal(np.diag(K_hat)[:, None], var)
        np.testing.assert_almost_equal(mu_hat, mu)

    def test_normalizer(self):
        self.setup_method()
        k = GPy.kern.RBF(1)
        Y = self.Y
        mu, std = Y.mean(0), Y.std(0)
        m = GPy.models.GPRegression(self.X, Y, kernel=k, normalizer=True)
        m.optimize(messages=True)
        assert m.checkgrad()
        k = GPy.kern.RBF(1)
        m2 = GPy.models.GPRegression(self.X, (Y - mu) / std, kernel=k, normalizer=False)
        m2[:] = m[:]

        mu1, var1 = m.predict(m.X, full_cov=True)
        mu2, var2 = m2.predict(m2.X, full_cov=True)
        np.testing.assert_allclose(mu1, (mu2 * std) + mu)
        np.testing.assert_allclose(var1, var2 * std**2)

        mu1, var1 = m.predict(m.X, full_cov=False)
        mu2, var2 = m2.predict(m2.X, full_cov=False)

        np.testing.assert_allclose(mu1, (mu2 * std) + mu)
        np.testing.assert_allclose(var1, var2 * std**2)

        q50n = m.predict_quantiles(m.X, (50,))
        q50 = m2.predict_quantiles(m2.X, (50,))

        np.testing.assert_allclose(q50n[0], (q50[0] * std) + mu)

        # Test variance component:
        qs = np.array([2.5, 97.5])
        # The quantiles get computed before unormalization
        # And transformed using the mean transformation:
        c = np.random.choice(self.X.shape[0])
        q95 = m2.predict_quantiles(self.X[[c]], qs)
        mu, var = m2.predict(self.X[[c]])
        from scipy.stats import norm

        np.testing.assert_allclose(
            (mu + (norm.ppf(qs / 100.0) * np.sqrt(var))).flatten(),
            np.array(q95).flatten(),
        )

    def test_normalizer_posterior_samples_and_log_predictive_density(self):
        np.random.seed(0)
        X = np.random.uniform(0, 10, (30, 1))
        Y = 50 + 10 * np.sin(X) + np.random.randn(30, 1)
        X_new = np.linspace(0, 10, 4)[:, None]
        Y_new = 50 + 10 * np.sin(X_new)
        m = GPy.models.GPRegression(X, Y, normalizer=True)
        m.optimize()
        mu, var = m.predict(X_new)

        # The noise of the samples is on the scale of Y, like the predicted variance
        samples = m.posterior_samples(X_new, size=40000)
        np.testing.assert_allclose(samples.mean(-1), mu, atol=0.1)
        np.testing.assert_allclose(samples.var(-1), var, rtol=0.05)

        # The density is of Y, not of the normalized Y
        expected = -0.5 * np.log(2 * np.pi * var) - 0.5 * (Y_new - mu) ** 2 / var
        np.testing.assert_allclose(m.log_predictive_density(X_new, Y_new), expected)
        np.testing.assert_allclose(
            m.log_predictive_density_sampling(X_new, Y_new, num_samples=20000),
            expected,
            atol=0.05,
        )

    def test_multioutput_posterior_samples_f_with_normalizer(self):
        np.random.seed(0)
        X = np.random.uniform(0, 10, (30, 1))
        Y = np.hstack([50 + 10 * np.sin(X), 3 * np.cos(X)]) + np.random.randn(30, 2)
        m = GPy.models.GPRegression(X, Y, normalizer=True)
        X_new = np.linspace(0, 10, 4)[:, None]
        mu, cov = m.predict_noiseless(X_new, full_cov=True)

        samples = m.posterior_samples_f(X_new, size=40000)
        assert samples.shape == (4, 2, 40000)
        for d in range(2):
            scale = np.sqrt(cov[:, :, d].diagonal().max())
            np.testing.assert_allclose(samples[:, d].mean(-1), mu[:, d], atol=0.05 * scale)
            np.testing.assert_allclose(np.cov(samples[:, d, :]), cov[:, :, d], atol=0.05 * scale**2)

    def test_multioutput_regression_with_normalizer(self):
        """
        Test that normalizing works in multi-output case
        """
        self.setup_method()

        # Create test inputs
        X = self.X
        Y1 = np.sin(X) + np.random.randn(*X.shape) * 0.2
        Y2 = -np.sin(X) + np.random.randn(*X.shape) * 0.05
        Y = np.hstack((Y1, Y2))

        mu, std = Y.mean(0), Y.std(0)
        m = GPy.models.GPRegression(X, Y, normalizer=True)
        m.optimize(messages=True)
        assert m.checkgrad()
        GPy.kern.RBF(1)
        m2 = GPy.models.GPRegression(X, (Y - mu) / std, normalizer=False)
        m2[:] = m[:]

        mu1, var1 = m.predict(m.X, full_cov=True)
        mu2, var2 = m2.predict(m2.X, full_cov=True)
        np.testing.assert_allclose(mu1, (mu2 * std) + mu)
        np.testing.assert_allclose(var1, var2[:, :, None] * std[None, None, :] ** 2)

        mu1, var1 = m.predict(m.X, full_cov=False)
        mu2, var2 = m2.predict(m2.X, full_cov=False)

        np.testing.assert_allclose(mu1, (mu2 * std) + mu)
        np.testing.assert_allclose(var1, var2 * std[None, :] ** 2)

        q50n = m.predict_quantiles(m.X, (50,))
        q50 = m2.predict_quantiles(m2.X, (50,))

        np.testing.assert_allclose(q50n[0], (q50[0] * std) + mu)

        # Test variance component:
        qs = np.array([2.5, 97.5])
        # The quantiles get computed before unormalization
        # And transformed using the mean transformation:
        c = np.random.choice(X.shape[0])
        q95 = m2.predict_quantiles(X[[c]], qs)
        mu, var = m2.predict(X[[c]])
        from scipy.stats import norm

        np.testing.assert_allclose(
            (mu.T + (norm.ppf(qs / 100.0) * np.sqrt(var))).T.flatten(),
            np.array(q95).flatten(),
        )

    @pytest.mark.skipif(autograd is None, reason="autograd not available to check gradients")
    def test_jacobian(self):
        import autograd.numpy as np
        import autograd as ag
        import GPy
        from GPy.models import GradientChecker, GPRegression

        def k(X, X2, alpha=1.0, lengthscale=None):
            if lengthscale is None:
                lengthscale = np.ones(X.shape[1])
            exp = 0.0
            for q in range(X.shape[1]):
                exp += ((X[:, [q]] - X2[:, [q]].T) / lengthscale[q]) ** 2
            # exp = np.sqrt(exp)
            return alpha * np.exp(-0.5 * exp)

        dk = ag.elementwise_grad(lambda x, x2: k(x, x2, alpha=ke.variance.values, lengthscale=ke.lengthscale.values))
        dkdk = ag.elementwise_grad(dk, argnum=1)

        ke = GPy.kern.RBF(1, ARD=True)
        # ke.randomize()
        ke.variance = 0.2  # .randomize()
        ke.lengthscale[:] = 0.5
        ke.randomize()
        X = np.linspace(-1, 1, 1000)[:, None]
        X2 = np.array([[0.0]]).T
        np.testing.assert_allclose(ke.gradients_X([[1.0]], X, X), dk(X, X))
        np.testing.assert_allclose(ke.gradients_XX([[1.0]], X, X).sum(0), dkdk(X, X))
        np.testing.assert_allclose(ke.gradients_X([[1.0]], X, X2), dk(X, X2))
        np.testing.assert_allclose(ke.gradients_XX([[1.0]], X, X2).sum(0), dkdk(X, X2))

        m = GPRegression(self.X, self.Y)

        def f(x):
            m.X[:] = x
            return m.log_likelihood()

        def df(x):
            m.X[:] = x
            return m.kern.gradients_X(m.grad_dict["dL_dK"], X)

        def ddf(x):
            m.X[:] = x
            return m.kern.gradients_XX(m.grad_dict["dL_dK"], X).sum(0)

        gc = GradientChecker(f, df, self.X)
        gc2 = GradientChecker(df, ddf, self.X)
        assert gc.checkgrad()
        assert gc2.checkgrad()

    @pytest.mark.parametrize("ARD", [False, True])
    def test_predict_jacobian_linear_kernel(self, ARD):
        """With a linear kernel the Jacobian is the weight vector, which has a closed form posterior."""
        rng = np.random.RandomState(0)
        X = rng.randn(10, 2)
        Y = X.dot([[1.0], [2.0]]) + 0.1 * rng.randn(10, 1)
        variances = np.array([1.5, 0.4]) if ARD else np.array([1.5])
        noise = 0.1
        kernel = GPy.kern.Linear(2, variances=variances, ARD=ARD)
        m = GPy.models.GPRegression(X, Y, kernel, noise_var=noise)

        weight_cov = np.linalg.inv(np.diag(1.0 / (variances * np.ones(2))) + X.T.dot(X) / noise)
        weight_mean = weight_cov.dot(X.T).dot(Y) / noise

        Xnew = rng.randn(3, 2)
        mean, var = m.predict_jacobian(Xnew)
        np.testing.assert_allclose(mean, np.tile(weight_mean, (3, 1, 1)), rtol=1e-5)
        np.testing.assert_allclose(var, np.tile(weight_cov, (3, 1, 1)), rtol=1e-5)
        _, var = m.predict_jacobian(Xnew, full_cov=True)
        np.testing.assert_allclose(var, np.tile(weight_cov, (3, 3, 1, 1)), rtol=1e-5)

    def test_predict_uncertain_inputs(self):
        """Projection of Gaussian through a linear function is still gaussian, and moments are analytical to compute, so we can check this case for predictions easily"""
        self.setup_method()

        X = np.linspace(-5, 5, 10)[:, None]
        Y = 2 * X + np.random.randn(*X.shape) * 1e-3
        m = GPy.models.BayesianGPLVM(Y, 1, X=X, kernel=GPy.kern.Linear(1), num_inducing=1)
        m.Gaussian_noise[:] = 1e-4
        m.X.mean[:] = X[:]
        m.X.variance[:] = 1e-5
        m.X.fix()
        m.optimize()
        X_pred_mu = np.random.randn(5, 1)
        X_pred_var = np.random.rand(5, 1) + 1e-5
        from GPy.core.parameterization.variational import NormalPosterior

        X_pred = NormalPosterior(X_pred_mu, X_pred_var)
        # mu = \\int f(x)q(x|mu,S) dx = \\int 2x.q(x|mu,S) dx = 2.mu
        # S = \\int (f(x) - m)^2q(x|mu,S) dx = \\int f(x)^2 q(x) dx - mu**2 = 4(mu^2 + S) - (2.mu)^2 = 4S
        Y_mu_true = 2 * X_pred_mu
        Y_var_true = 4 * X_pred_var
        Y_mu_pred, Y_var_pred = m.predict_noiseless(X_pred)
        np.testing.assert_allclose(Y_mu_true, Y_mu_pred, rtol=1e-3)
        np.testing.assert_allclose(Y_var_true, Y_var_pred, rtol=1e-3)

    def test_sparse_raw_predict(self):
        self.setup_method()

        k = GPy.kern.RBF(1)
        m = GPy.models.SparseGPRegression(self.X, self.Y, kernel=k)
        m.randomize()
        Z = m.Z[:]

        # Not easy to check if woodbury_inv is correct in itself as it requires a large derivation and expression
        Kinv = m.posterior.woodbury_inv
        K_hat = k.K(self.X_new) - k.K(self.X_new, Z).dot(Kinv).dot(k.K(Z, self.X_new))
        # K_hat = np.clip(K_hat, 1e-15, np.inf)

        mu, covar = m.predict_noiseless(self.X_new, full_cov=True)
        assert mu.shape == (self.N_new, self.D)
        assert covar.shape == (self.N_new, self.N_new)
        np.testing.assert_almost_equal(K_hat, covar)
        # np.testing.assert_almost_equal(mu_hat, mu)

        mu, var = m.predict_noiseless(self.X_new)
        assert mu.shape == (self.N_new, self.D)
        assert var.shape == (self.N_new, 1)
        np.testing.assert_almost_equal(np.diag(K_hat)[:, None], var)
        # np.testing.assert_almost_equal(mu_hat, mu)

    def test_likelihood_replicate(self):
        self.setup_method()

        m = GPy.models.GPRegression(self.X, self.Y)
        m2 = GPy.models.GPRegression(self.X, self.Y)
        np.testing.assert_equal(m.log_likelihood(), m2.log_likelihood())
        m.randomize()
        m2[:] = m[""].values()
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())
        m.randomize()
        m2[""] = m[:]
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())
        m.randomize()
        m2[:] = m[:]
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())
        m.randomize()
        m2[""] = m[""]
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())

        m.kern.lengthscale.randomize()
        m2[:] = m[:]
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())

        m.Gaussian_noise.randomize()
        m2[:] = m[:]
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())

        m[".*var"] = 2
        m2[".*var"] = m[".*var"]
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())

    def test_likelihood_set(self):
        self.setup_method()

        m = GPy.models.GPRegression(self.X, self.Y)
        m2 = GPy.models.GPRegression(self.X, self.Y)
        np.testing.assert_equal(m.log_likelihood(), m2.log_likelihood())

        m.kern.lengthscale.randomize()
        m2.kern.lengthscale = m.kern.lengthscale
        np.testing.assert_equal(m.log_likelihood(), m2.log_likelihood())

        m.kern.lengthscale.randomize()
        m2[".*lengthscale"] = m.kern.lengthscale
        np.testing.assert_equal(m.log_likelihood(), m2.log_likelihood())

        m.kern.lengthscale.randomize()
        m2[".*lengthscale"] = m.kern[".*lengthscale"]
        np.testing.assert_equal(m.log_likelihood(), m2.log_likelihood())

        m.kern.lengthscale.randomize()
        m2.kern.lengthscale = m.kern[".*lengthscale"]
        np.testing.assert_equal(m.log_likelihood(), m2.log_likelihood())

    def test_missing_data(self):
        self.setup_method()

        Q = 4

        k = GPy.kern.Linear(Q, ARD=True) + GPy.kern.White(Q, np.exp(-2))  # + kern.bias(Q)
        m = _create_missing_data_model(k, Q)
        assert m.checkgrad()
        mul, varl = m.predict(m.X)

        k = GPy.kern.RBF(Q, ARD=True) + GPy.kern.White(Q, np.exp(-2))  # + kern.bias(Q)
        m2 = _create_missing_data_model(k, Q)
        assert m.checkgrad()
        m2.kern.rbf.lengthscale[:] = 1e6

        m2.X[:] = m.X.param_array
        m2.likelihood[:] = m.likelihood[:]
        m2.kern.white[:] = m.kern.white[:]
        mu, var = m.predict(m.X)
        np.testing.assert_allclose(mul, mu)
        np.testing.assert_allclose(varl, var)

        q50 = m.predict_quantiles(m.X, (50,))
        np.testing.assert_allclose(mul, q50[0])

    def test_likelihood_replicate_kern(self):
        self.setup_method()

        m = GPy.models.GPRegression(self.X, self.Y)
        m2 = GPy.models.GPRegression(self.X, self.Y)
        np.testing.assert_equal(m.log_likelihood(), m2.log_likelihood())
        m.kern.randomize()
        m2.kern[""] = m.kern[:]
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())
        m.kern.randomize()
        m2.kern[:] = m.kern[:]
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())
        m.kern.randomize()
        m2.kern[""] = m.kern[""]
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())
        m.kern.randomize()
        m2.kern[:] = m.kern[""].values()
        np.testing.assert_almost_equal(m.log_likelihood(), m2.log_likelihood())

    def test_big_model(self):
        self.setup_method()

        m = GPy.examples.dimensionality_reduction.mrd_simulation(optimize=0, plot=0, plot_sim=0)
        m.X.fix()
        print(m)
        m.unfix()
        m.checkgrad()
        print(m)
        m.fix()
        print(m)
        m.inducing_inputs.unfix()
        print(m)
        m.checkgrad()
        m.unfix()
        m.checkgrad()
        m.checkgrad()
        print(m)

    def test_mrd(self):
        from GPy.inference.latent_function_inference import InferenceMethodList, VarDTC
        from GPy.likelihoods import Gaussian

        self.setup_method()

        Y1 = np.random.normal(0, 1, (40, 13))
        Y2 = np.random.normal(0, 1, (40, 6))
        Y3 = np.random.normal(0, 1, (40, 8))
        Q = 5
        m = GPy.models.MRD(
            dict(data1=Y1, data2=Y2, data3=Y3),
            Q,
        )
        m.randomize()
        assert m.checkgrad()

        m = GPy.models.MRD(
            dict(data1=Y1, data2=Y2, data3=Y3),
            Q,
            initx="PCA_single",
            initz="random",
            kernel=[GPy.kern.RBF(Q, ARD=1) for _ in range(3)],
            inference_method=InferenceMethodList([VarDTC() for _ in range(3)]),
            likelihoods=[Gaussian(name=f"Gaussian_noise_{i}") for i in range(3)],
        )
        m.randomize()
        assert m.checkgrad()

        m = GPy.models.MRD(
            dict(data1=Y1, data2=Y2, data3=Y3),
            Q,
            initx="random",
            initz="random",
            kernel=GPy.kern.RBF(Q, ARD=1),
        )
        m.randomize()
        assert m.checkgrad()

        m = GPy.models.MRD(
            dict(data1=Y1, data2=Y2, data3=Y3),
            Q,
            X=np.random.normal(0, 1, size=(40, Q)),
            X_variance=False,
            kernel=GPy.kern.RBF(Q, ARD=1),
            likelihoods=[Gaussian(name=f"Gaussian_noise_{i}") for i in range(3)],
        )
        m.randomize()
        assert m.checkgrad()

        X = np.random.normal(0, 1, size=(40, Q))
        Z = np.random.normal(0, 1, size=(7, Q))
        m = GPy.models.MRD(
            dict(data1=Y1, data2=Y2, data3=Y3),
            Q,
            X=X,
            Z=Z,
            num_inducing=10,
            kernel=GPy.kern.RBF(Q, ARD=1),
        )
        np.testing.assert_array_equal(np.asarray(m.Z), Z)
        assert m.num_inducing == Z.shape[0]
        m.randomize()
        assert m.checkgrad()

    def test_mrd_shared_latent_elbo_parity(self):
        rng = np.random.default_rng(0)
        N, Q, M = 15, 2, 6
        Y1 = rng.standard_normal((N, 4))
        Y2 = rng.standard_normal((N, 5))
        X = rng.standard_normal((N, Q))
        Xv = np.full((N, Q), 0.25)
        Z = X[:M].copy()
        k1 = GPy.kern.RBF(Q, ARD=True)
        k2 = GPy.kern.RBF(Q, ARD=True)

        mrd = GPy.models.MRD([Y1, Y2], Q, X=X.copy(), X_variance=Xv.copy(), Z=Z.copy(), kernel=[k1.copy(), k2.copy()])
        # Mutate shared X and Z directly (previously left child views stale)
        X_new = X * 1.3 + 0.1
        Xv_new = np.full((N, Q), 0.15)
        Z_new = Z * 0.8
        mrd.X.mean[:] = X_new
        mrd.X.variance[:] = Xv_new
        mrd.Z[:] = Z_new

        b1 = GPy.models.BayesianGPLVM(Y1, Q, X=X_new.copy(), X_variance=Xv_new.copy(), Z=Z_new.copy(), kernel=k1.copy())
        b2 = GPy.models.BayesianGPLVM(Y2, Q, X=X_new.copy(), X_variance=Xv_new.copy(), Z=Z_new.copy(), kernel=k2.copy())
        kl = np.asarray(mrd.variational_prior.KL_divergence(mrd.X)).item()
        expected = np.asarray(b1.log_likelihood()).item() + np.asarray(b2.log_likelihood()).item() + kl
        np.testing.assert_allclose(np.asarray(mrd.log_likelihood()).item(), expected, rtol=1e-12, atol=1e-12)

        # Also check when a child view is completely fixed and X changes via trigger_update
        mrd.bgplvms[0].fix()
        X_new2 = X_new * 0.7
        mrd.X.mean[:] = X_new2
        mrd.trigger_update()
        b1_2 = GPy.models.BayesianGPLVM(
            Y1, Q, X=X_new2.copy(), X_variance=Xv_new.copy(), Z=Z_new.copy(), kernel=k1.copy()
        )
        b2_2 = GPy.models.BayesianGPLVM(
            Y2, Q, X=X_new2.copy(), X_variance=Xv_new.copy(), Z=Z_new.copy(), kernel=k2.copy()
        )
        kl2 = np.asarray(mrd.variational_prior.KL_divergence(mrd.X)).item()
        expected2 = np.asarray(b1_2.log_likelihood()).item() + np.asarray(b2_2.log_likelihood()).item() + kl2
        np.testing.assert_allclose(np.asarray(mrd.log_likelihood()).item(), expected2, rtol=1e-12, atol=1e-12)
        assert mrd.checkgrad()

    def test_model_set_params(self):
        self.setup_method()

        m = GPy.models.GPRegression(self.X, self.Y)
        lengthscale = np.random.uniform()
        m.kern.lengthscale = lengthscale
        np.testing.assert_equal(m.kern.lengthscale, lengthscale)
        m.kern.lengthscale *= 1
        m[".*var"] -= 0.1
        np.testing.assert_equal(m.kern.lengthscale, lengthscale)
        m.optimize()
        print(m)

    def test_model_updates(self):
        self.setup_method()

        Y1 = np.random.normal(0, 1, (40, 13))
        Y2 = np.random.normal(0, 1, (40, 6))
        m = GPy.models.MRD([Y1, Y2], 5)
        self.count = 0
        m.add_observer(self, self._count_updates, -2000)
        m.update_model(False)
        m[".*Gaussian"] = 0.001
        assert self.count == 0
        m[".*Gaussian"].constrain_bounded(0, 0.01)
        assert self.count == 0
        m.Z.fix()
        assert self.count == 0
        m.update_model(True)
        assert self.count == 1

    def _count_updates(self, me, which):
        self.count += 1

    def test_model_optimize(self):
        self.setup_method()

        X = np.random.uniform(-3.0, 3.0, (20, 1))
        Y = np.sin(X) + np.random.randn(20, 1) * 0.05
        m = GPy.models.GPRegression(X, Y)
        m.optimize()
        print(m)

    def test_input_warped_gp_identity(self):
        """
        A InputWarpedGP with the identity warping function should be
        equal to a standard GP.
        """
        self.setup_method()

        k = GPy.kern.RBF(1)
        m = GPy.models.GPRegression(self.X, self.Y, kernel=k)
        m.optimize()
        preds = m.predict(self.X)

        warp_k = GPy.kern.RBF(1)
        warp_f = GPy.util.input_warping_functions.IdentifyWarping()
        warp_m = GPy.models.InputWarpedGP(self.X, self.Y, kernel=warp_k, warping_function=warp_f)
        warp_m.optimize()
        warp_preds = warp_m.predict(self.X)

        np.testing.assert_almost_equal(preds, warp_preds, decimal=4)

    def test_input_warped_gp_predictions(self):
        """
        All predictions of an InputWarpedGP should be those of a standard GP
        on the warped inputs.
        """
        np.random.seed(0)
        X = np.random.uniform(0, 10, (25, 1))
        Y = np.log(X + 0.1)
        X_new = np.array([[0.5], [3.3], [9.0]])
        Y_new = np.log(X_new + 0.1)

        warp_m = GPy.models.InputWarpedGP(X, Y, kernel=GPy.kern.RBF(1), normalizer=True)
        warp_m.warping_function[:] = [0.5, 1.8]
        X_warped = warp_m.transform_data(X_new, test_data=True)
        m = GPy.models.GPRegression(warp_m.X, Y, kernel=GPy.kern.RBF(1), normalizer=True)

        for warped, expected in [
            (warp_m.predict(X_new), m.predict(X_warped)),
            (warp_m.predict_noiseless(X_new), m.predict_noiseless(X_warped)),
            (warp_m.predict_quantiles(X_new), m.predict_quantiles(X_warped)),
            (warp_m.log_predictive_density(X_new, Y_new), m.log_predictive_density(X_warped, Y_new)),
            (warp_m.posterior_samples_f(X_new, rng=1), m.posterior_samples_f(X_warped, rng=1)),
            (
                warp_m.posterior_covariance_between_points(X_new, X[:2], include_likelihood=False),
                m.posterior_covariance_between_points(X_warped, warp_m.X[:2], include_likelihood=False),
            ),
        ]:
            np.testing.assert_allclose(warped, expected)

    def test_kumar_warping_gradient(self):
        self.setup_method()

        n_X = 100
        np.random.seed(0)
        X = np.random.randn(n_X, 2)
        Y = np.sum(np.sin(X), 1).reshape(n_X, 1)

        k1 = GPy.kern.Linear(2)
        m1 = GPy.models.InputWarpedGP(X, Y, kernel=k1)
        m1.randomize()
        assert m1.checkgrad()

        k2 = GPy.kern.RBF(2)
        m2 = GPy.models.InputWarpedGP(X, Y, kernel=k2)
        m2.randomize()
        m2.checkgrad()
        assert m2.checkgrad()

        k3 = GPy.kern.Matern52(2)
        m3 = GPy.models.InputWarpedGP(X, Y, kernel=k3)
        m3.randomize()
        m3.checkgrad()
        assert m3.checkgrad()

    def test_kumar_warping_parameters(self):
        self.setup_method()

        np.random.seed(1)
        X = np.random.rand(5, 2)
        epsilon = 1e-6

        # testing warping indices
        warping_ind_1 = [0, 1, 2]
        warping_ind_2 = [-1, 1, 2]
        warping_ind_3 = [0, 1.5, 2]
        with pytest.raises(ValueError):
            GPy.util.input_warping_functions.KumarWarping(X, warping_ind_1)

        with pytest.raises(ValueError):
            GPy.util.input_warping_functions.KumarWarping(X, warping_ind_2)

        with pytest.raises(ValueError):
            GPy.util.input_warping_functions.KumarWarping(X, warping_ind_3)

        # testing Xmin and Xmax
        Xmin_1, Xmax_1 = None, [1, 1]
        Xmin_2, Xmax_2 = [0, 0], None
        Xmin_3, Xmax_3 = [0, 0, 0], [1, 1]

        with pytest.raises(ValueError):
            GPy.util.input_warping_functions.KumarWarping(X, [0, 1], epsilon, Xmin_1, Xmax_1)

        with pytest.raises(ValueError):
            GPy.util.input_warping_functions.KumarWarping(X, [0, 1], epsilon, Xmin_2, Xmax_2)

        with pytest.raises(ValueError):
            GPy.util.input_warping_functions.KumarWarping(X, [0, 1], epsilon, Xmin_3, Xmax_3)

    def test_warped_gp_identity(self):
        """
        A WarpedGP with the identity warping function should be
        equal to a standard GP.
        """
        self.setup_method()

        k = GPy.kern.RBF(1)
        m = GPy.models.GPRegression(self.X, self.Y, kernel=k)
        m.optimize()
        preds = m.predict(self.X)

        warp_k = GPy.kern.RBF(1)
        warp_f = GPy.util.warping_functions.IdentityFunction(closed_inverse=False)
        warp_m = GPy.models.WarpedGP(self.X, self.Y, kernel=warp_k, warping_function=warp_f)
        warp_m.optimize()
        warp_preds = warp_m.predict(self.X)

        warp_k_exact = GPy.kern.RBF(1)
        warp_f_exact = GPy.util.warping_functions.IdentityFunction()
        warp_m_exact = GPy.models.WarpedGP(self.X, self.Y, kernel=warp_k_exact, warping_function=warp_f_exact)
        warp_m_exact.optimize()
        warp_preds_exact = warp_m_exact.predict(self.X)

        np.testing.assert_almost_equal(preds, warp_preds, decimal=4)
        np.testing.assert_almost_equal(preds, warp_preds_exact, decimal=4)

    def test_warped_gp_log(self):
        """
        A WarpedGP with the log warping function should be
        equal to a standard GP with log labels.
        Note that we predict the median here.
        """
        self.setup_method()

        k = GPy.kern.RBF(1)
        Y = np.abs(self.Y)
        logY = np.log(Y)
        m = GPy.models.GPRegression(self.X, logY, kernel=k)
        m.optimize()
        preds = m.predict(self.X)[0]

        warp_k = GPy.kern.RBF(1)
        warp_f = GPy.util.warping_functions.LogFunction(closed_inverse=False)
        warp_m = GPy.models.WarpedGP(self.X, Y, kernel=warp_k, warping_function=warp_f)
        warp_m.optimize()
        warp_preds = warp_m.predict(self.X, median=True)[0]

        warp_k_exact = GPy.kern.RBF(1)
        warp_f_exact = GPy.util.warping_functions.LogFunction()
        warp_m_exact = GPy.models.WarpedGP(self.X, Y, kernel=warp_k_exact, warping_function=warp_f_exact)
        warp_m_exact.optimize(messages=True)
        warp_preds_exact = warp_m_exact.predict(self.X, median=True)[0]

        np.testing.assert_almost_equal(np.exp(preds), warp_preds, decimal=4)
        np.testing.assert_almost_equal(np.exp(preds), warp_preds_exact, decimal=4)

    def test_warped_gp_log_outputs_are_on_the_scale_of_y(self):
        """
        With a log warping, a WarpedGP is a GP on log(Y): its samples and
        quantiles are the exponentials of those of that GP.
        """
        self.setup_method()
        Y = np.exp(self.Y)
        warp_m = GPy.models.WarpedGP(self.X, Y, warping_function=GPy.util.warping_functions.LogFunction())
        m = GPy.models.GPRegression(self.X, np.log(Y))

        samples = warp_m.posterior_samples(self.X, size=3, rng=1)
        np.testing.assert_allclose(samples, np.exp(m.posterior_samples(self.X, size=3, rng=1)))
        np.testing.assert_allclose(warp_m.predict_quantiles(self.X), np.exp(m.predict_quantiles(self.X)))

        warp_m.predict_in_warped_space = False
        np.testing.assert_allclose(
            warp_m.posterior_samples(self.X, size=3, rng=1), m.posterior_samples(self.X, size=3, rng=1)
        )

    def test_warped_gp_normalizer(self):
        """
        A WarpedGP with normalizer=True is the model of the standardized Y,
        with its outputs mapped back to the scale of Y.
        """
        self.setup_method()
        Y = 100 * self.Y + 500
        mean, std = Y.mean(0), Y.std(0)

        def model(Y, normalizer):
            warping = GPy.util.warping_functions.TanhFunction(2)
            return GPy.models.WarpedGP(self.X, Y, warping_function=warping, normalizer=normalizer, rng=0)

        m = model(Y, True)
        ref = model((Y - mean) / std, False)
        mu, var = m.predict(self.X)
        ref_mu, ref_var = ref.predict(self.X)

        np.testing.assert_allclose(mu, ref_mu * std + mean)
        np.testing.assert_allclose(var, ref_var * std**2)
        np.testing.assert_allclose(m.predict_quantiles(self.X), [q * std + mean for q in ref.predict_quantiles(self.X)])
        np.testing.assert_allclose(
            m.posterior_samples(self.X, size=3, rng=1), ref.posterior_samples(self.X, size=3, rng=1) * std + mean
        )
        np.testing.assert_allclose(
            m.log_predictive_density(self.X, Y), ref.log_predictive_density(self.X, (Y - mean) / std) - np.log(std)
        )

        m.predict_in_warped_space = ref.predict_in_warped_space = False
        np.testing.assert_allclose(m.predict(self.X), ref.predict(self.X))

    def test_warped_gp_cubic_sine(self):
        """
        A test replicating the cubic sine regression problem from
        Snelson's paper. This test doesn't have any assertions, it's
        just to ensure coverage of the tanh warping function code.
        """
        self.setup_method()
        max_iters = 100

        X = (2 * np.pi) * np.random.random(151) - np.pi
        Y = np.sin(X) + np.random.normal(0, 0.2, 151)
        Y = np.cbrt(Y)
        X = X[:, None]
        Y = Y[:, None]

        warp_m = GPy.models.WarpedGP(X, Y)  # , kernel=warp_k)#, warping_function=warp_f)
        warp_m[r".*\.d"].constrain_fixed(1.0)
        warp_m.optimize_restarts(parallel=False, robust=False, num_restarts=5, max_iters=max_iters)
        warp_m.predict(X)
        warp_m.predict_quantiles(X)
        warp_m.log_predictive_density(X, Y)
        warp_m.predict_in_warped_space = False
        warp_m.plot()
        warp_m.predict_in_warped_space = True
        warp_m.plot()

    def test_offset_regression(self):
        # Tests GPy.models.GPOffsetRegression. Using two small time series
        # from a sine wave, we confirm the algorithm determines that the
        # likelihood is maximised when the offset hyperparameter is approximately
        # equal to the actual offset in X between the two time series.
        self.setup_method()

        offset = 3
        X1 = np.arange(0, 50, 5.0)[:, None]
        X2 = np.arange(0 + offset, 50 + offset, 5.0)[:, None]
        X = np.vstack([X1, X2])
        ind = np.vstack([np.zeros([10, 1]), np.ones([10, 1])])
        X = np.hstack([X, ind])
        Y = np.sin((X[0:10, 0]) / 30.0)[:, None]
        Y = np.vstack([Y, Y])

        m = GPy.models.GPOffsetRegression(X, Y)
        m.rbf.lengthscale = 5.0  # make it something other than one to check our gradients properly!
        assert m.checkgrad(), "Gradients of offset parameters don't match numerical approximations."
        m.optimize()
        assert np.abs(m.offset[0] - offset) < 0.1, (
            f"GPOffsetRegression model failing to estimate correct offset (value estimated = {m.offset[0]:0.2f} instead of {offset:0.2f})"
        )

    def test_logistic_basis_func_gradients(self):
        self.setup_method()

        X = np.random.uniform(-4, 4, (20, 5))
        points = np.random.uniform(X.min(0), X.max(0), X.shape[1])
        ks = []
        for i in range(points.shape[0]):
            if (i % 2 == 0) and (i % 3 != 0):
                with pytest.raises(AssertionError):
                    GPy.kern.LogisticBasisFuncKernel(1, points, ARD=i % 2 == 0, ARD_slope=i % 3 == 0, active_dims=[i])
            else:
                ks.append(
                    GPy.kern.LogisticBasisFuncKernel(1, points, ARD=i % 2 == 0, ARD_slope=i % 3 == 0, active_dims=[i])
                )
        k = GPy.kern.Add(ks)
        k.randomize()

        Y = np.random.normal(0, 1, (X.shape[0], 1))
        m = GPy.models.GPRegression(X, Y, kernel=k.copy())
        assert m.checkgrad()

    def test_posterior_inf_basis_funcs(self):
        self.setup_method()

        X = np.random.uniform(-4, 1, (50, 1))

        # Logistic:
        k = GPy.kern.LogisticBasisFuncKernel(1, [0, -2])

        true_w = [1, 2]
        true_slope = [5, -2]

        Y = 0
        for w, s, c in zip(true_w, true_slope, k.centers[0], strict=False):
            Y += w / (1 + np.exp(-s * (X - c)))
        Y += np.random.normal(0, 0.000001)

        m = GPy.models.GPRegression(X, Y, kernel=k.copy())
        # m.likelihood.fix(1e-6)
        m.optimize()

        wu, wv = m.kern.posterior_inf()
        # _sort = np.argsort(wu.flat)

        # from scipy.stats import norm
        # confidence_intervals = np.array(norm.interval(.95, loc=wu.flat[_sort], scale=np.sqrt(np.diag(wv))[_sort])).T
        # for i in range(wu.size):
        #    s,t = confidence_intervals[i]
        #    v = true_w[i]
        #    assert ((s<v)&(v<t)), "didnt find true w within the 95% confidence interval of the predicted values"

        np.testing.assert_allclose(np.sort(wu.flat), np.sort(true_w), rtol=1e-4)
        np.testing.assert_allclose(np.diag(wv), 0, atol=1e-4)
        np.testing.assert_allclose(np.sort(m.kern.slope.flat), np.sort(true_slope), rtol=1e-4)


class TestGradient:
    def setup_method(self):
        ######################################
        # # 1 dimensional example

        # sample inputs and outputs
        self.X1D = np.random.uniform(-3.0, 3.0, (20, 1))
        self.Y1D = np.sin(self.X1D) + np.random.randn(20, 1) * 0.05

        ######################################
        # # 2 dimensional example

        # sample inputs and outputs
        self.X2D = np.random.uniform(-3.0, 3.0, (40, 2))
        self.Y2D = np.sin(self.X2D[:, 0:1]) * np.sin(self.X2D[:, 1:2]) + np.random.randn(40, 1) * 0.05

    def check_model(self, kern, model_type="GPRegression", dimension=1, uncertain_inputs=False):
        # Get the correct gradients
        if dimension == 1:
            X = self.X1D
            Y = self.Y1D
        else:
            X = self.X2D
            Y = self.Y2D
        # Get model type (GPRegression, SparseGPRegression, etc)
        model_fit = getattr(GPy.models, model_type)

        # noise = GPy.kern.White(dimension)
        kern = kern  #  + noise
        if uncertain_inputs:
            m = model_fit(X, Y, kernel=kern, X_variance=np.random.rand(X.shape[0], X.shape[1]))
        else:
            m = model_fit(X, Y, kernel=kern)
        m.randomize()
        # contrain all parameters to be positive
        assert m.checkgrad()

    def test_GPRegression_rbf_1d(self):
        """Testing the GP regression with rbf kernel with white kernel on 1d data"""
        self.setup_method()
        rbf = GPy.kern.RBF(1)
        self.check_model(rbf, model_type="GPRegression", dimension=1)

    def test_GPRegression_rbf_2D(self):
        """Testing the GP regression with rbf kernel on 2d data"""
        self.setup_method()
        rbf = GPy.kern.RBF(2)
        self.check_model(rbf, model_type="GPRegression", dimension=2)

    def test_GPRegression_rbf_ARD_2D(self):
        """Testing the GP regression with rbf kernel on 2d data"""
        self.setup_method()
        k = GPy.kern.RBF(2, ARD=True)
        self.check_model(k, model_type="GPRegression", dimension=2)

    def test_GPRegression_mlp_1d(self):
        """Testing the GP regression with mlp kernel with white kernel on 1d data"""
        self.setup_method()
        mlp = GPy.kern.MLP(1)
        self.check_model(mlp, model_type="GPRegression", dimension=1)

    # TODO:
    # def test_GPRegression_poly_1d(self):
    #    ''' Testing the GP regression with polynomial kernel with white kernel on 1d data '''
    #    mlp = GPy.kern.Poly(1, degree=5)
    #    self.check_model(mlp, model_type='GPRegression', dimension=1)

    def test_GPRegression_matern52_1D(self):
        """Testing the GP regression with matern52 kernel on 1d data"""
        self.setup_method()
        matern52 = GPy.kern.Matern52(1)
        self.check_model(matern52, model_type="GPRegression", dimension=1)

    def test_GPRegression_matern52_2D(self):
        """Testing the GP regression with matern52 kernel on 2d data"""
        self.setup_method()
        matern52 = GPy.kern.Matern52(2)
        self.check_model(matern52, model_type="GPRegression", dimension=2)

    def test_GPRegression_matern52_ARD_2D(self):
        """Testing the GP regression with matern52 kernel on 2d data"""
        self.setup_method()
        matern52 = GPy.kern.Matern52(2, ARD=True)
        self.check_model(matern52, model_type="GPRegression", dimension=2)

    def test_GPRegression_matern32_1D(self):
        """Testing the GP regression with matern32 kernel on 1d data"""
        self.setup_method()
        matern32 = GPy.kern.Matern32(1)
        self.check_model(matern32, model_type="GPRegression", dimension=1)

    def test_GPRegression_matern32_2D(self):
        """Testing the GP regression with matern32 kernel on 2d data"""
        self.setup_method()
        matern32 = GPy.kern.Matern32(2)
        self.check_model(matern32, model_type="GPRegression", dimension=2)

    def test_GPRegression_matern32_ARD_2D(self):
        """Testing the GP regression with matern32 kernel on 2d data"""
        self.setup_method()
        matern32 = GPy.kern.Matern32(2, ARD=True)
        self.check_model(matern32, model_type="GPRegression", dimension=2)

    def test_GPRegression_exponential_1D(self):
        """Testing the GP regression with exponential kernel on 1d data"""
        self.setup_method()
        exponential = GPy.kern.Exponential(1)
        self.check_model(exponential, model_type="GPRegression", dimension=1)

    def test_GPRegression_exponential_2D(self):
        """Testing the GP regression with exponential kernel on 2d data"""
        self.setup_method()
        exponential = GPy.kern.Exponential(2)
        self.check_model(exponential, model_type="GPRegression", dimension=2)

    def test_GPRegression_exponential_ARD_2D(self):
        """Testing the GP regression with exponential kernel on 2d data"""
        self.setup_method()
        exponential = GPy.kern.Exponential(2, ARD=True)
        self.check_model(exponential, model_type="GPRegression", dimension=2)

    def test_GPRegression_bias_kern_1D(self):
        """Testing the GP regression with bias kernel on 1d data"""
        self.setup_method()
        bias = GPy.kern.Bias(1)
        self.check_model(bias, model_type="GPRegression", dimension=1)

    def test_GPRegression_bias_kern_2D(self):
        """Testing the GP regression with bias kernel on 2d data"""
        self.setup_method()
        bias = GPy.kern.Bias(2)
        self.check_model(bias, model_type="GPRegression", dimension=2)

    def test_GPRegression_linear_kern_1D_ARD(self):
        """Testing the GP regression with linear kernel on 1d data"""
        self.setup_method()
        linear = GPy.kern.Linear(1, ARD=True)
        self.check_model(linear, model_type="GPRegression", dimension=1)

    def test_GPRegression_linear_kern_2D_ARD(self):
        """Testing the GP regression with linear kernel on 2d data"""
        self.setup_method()
        linear = GPy.kern.Linear(2, ARD=True)
        self.check_model(linear, model_type="GPRegression", dimension=2)

    def test_GPRegression_linear_kern_1D(self):
        """Testing the GP regression with linear kernel on 1d data"""
        self.setup_method()
        linear = GPy.kern.Linear(1)
        self.check_model(linear, model_type="GPRegression", dimension=1)

    def test_GPRegression_linear_kern_2D(self):
        """Testing the GP regression with linear kernel on 2d data"""
        self.setup_method()
        linear = GPy.kern.Linear(2)
        self.check_model(linear, model_type="GPRegression", dimension=2)

    def test_SparseGPRegression_rbf_white_kern_1d(self):
        """Testing the sparse GP regression with rbf kernel with white kernel on 1d data"""
        self.setup_method()
        rbf = GPy.kern.RBF(1)
        self.check_model(rbf, model_type="SparseGPRegression", dimension=1)

    def test_SparseGPRegression_rbf_white_kern_2D(self):
        """Testing the sparse GP regression with rbf kernel on 2d data"""
        self.setup_method()
        rbf = GPy.kern.RBF(2)
        self.check_model(rbf, model_type="SparseGPRegression", dimension=2)

    def test_SparseGPRegression_rbf_linear_white_kern_1D(self):
        """Testing the sparse GP regression with rbf kernel on 1d data"""
        self.setup_method()
        rbflin = GPy.kern.RBF(1) + GPy.kern.Linear(1) + GPy.kern.White(1, 1e-5)
        self.check_model(rbflin, model_type="SparseGPRegression", dimension=1)

    def test_SparseGPRegression_rbf_linear_white_kern_2D(self):
        """Testing the sparse GP regression with rbf kernel on 2d data"""
        self.setup_method()
        rbflin = GPy.kern.RBF(2) + GPy.kern.Linear(2)
        self.check_model(rbflin, model_type="SparseGPRegression", dimension=2)

    def test_SparseGPRegression_rbf_white_kern_2D_uncertain_inputs(self):
        """Testing the sparse GP regression with rbf, linear kernel on 2d data with uncertain inputs"""
        self.setup_method()
        rbflin = GPy.kern.RBF(2) + GPy.kern.White(2)
        self.check_model(rbflin, model_type="SparseGPRegression", dimension=2, uncertain_inputs=1)

    def test_SparseGPRegression_rbf_white_kern_1D_uncertain_inputs(self):
        """Testing the sparse GP regression with rbf, linear kernel on 1d data with uncertain inputs"""
        self.setup_method()
        rbflin = GPy.kern.RBF(1) + GPy.kern.White(1)
        self.check_model(rbflin, model_type="SparseGPRegression", dimension=1, uncertain_inputs=1)

    def test_TPRegression_matern52_1D(self):
        """Testing the TP regression with matern52 kernel on 1d data"""
        self.setup_method()
        matern52 = GPy.kern.Matern52(1) + GPy.kern.White(1)
        self.check_model(matern52, model_type="TPRegression", dimension=1)

    @pytest.mark.skip(
        reason="No idea why this fails all of a sudden but need to go ahead."
    )  # TODO: fix this, btw.: does not fail on macos?!
    def test_TPRegression_rbf_2D(self):
        """Testing the TP regression with rbf kernel on 2d data"""
        self.setup_method()
        rbf = GPy.kern.RBF(2)
        self.check_model(rbf, model_type="TPRegression", dimension=2)

    def test_TPRegression_rbf_ARD_2D(self):
        """Testing the GP regression with rbf kernel on 2d data"""
        self.setup_method()
        k = GPy.kern.RBF(2, ARD=True)
        self.check_model(k, model_type="TPRegression", dimension=2)

    def test_TPRegression_matern52_2D(self):
        """Testing the TP regression with matern52 kernel on 2d data"""
        self.setup_method()
        matern52 = GPy.kern.Matern52(2)
        self.check_model(matern52, model_type="TPRegression", dimension=2)

    def test_TPRegression_matern52_ARD_2D(self):
        """Testing the TP regression with matern52 kernel on 2d data"""
        self.setup_method()
        matern52 = GPy.kern.Matern52(2, ARD=True)
        self.check_model(matern52, model_type="TPRegression", dimension=2)

    def test_TPRegression_matern32_1D(self):
        """Testing the TP regression with matern32 kernel on 1d data"""
        self.setup_method()
        matern32 = GPy.kern.Matern32(1)
        self.check_model(matern32, model_type="TPRegression", dimension=1)

    def test_TPRegression_matern32_2D(self):
        """Testing the TP regression with matern32 kernel on 2d data"""
        self.setup_method()
        matern32 = GPy.kern.Matern32(2)
        self.check_model(matern32, model_type="TPRegression", dimension=2)

    def test_TPRegression_matern32_ARD_2D(self):
        """Testing the TP regression with matern32 kernel on 2d data"""
        self.setup_method()
        matern32 = GPy.kern.Matern32(2, ARD=True)
        self.check_model(matern32, model_type="TPRegression", dimension=2)

    def test_GPLVM_rbf_bias_white_kern_2D(self):
        """Testing GPLVM with rbf + bias kernel"""
        self.setup_method()
        N, input_dim, _D = 50, 1, 2
        X = np.random.rand(N, input_dim)
        k = (
            GPy.kern.RBF(input_dim, 0.5, 0.9 * np.ones((1,)))
            + GPy.kern.Bias(input_dim, 0.1)
            + GPy.kern.White(input_dim, 0.05)
            + GPy.kern.Matern32(input_dim)
            + GPy.kern.Matern52(input_dim)
        )
        K = k.K(X)
        Y = np.random.multivariate_normal(np.zeros(N), K, input_dim).T
        m = GPy.models.GPLVM(Y, input_dim, kernel=k)
        assert m.checkgrad()

    def test_SparseGPLVM_rbf_bias_white_kern_2D(self):
        """Testing GPLVM with rbf + bias kernel"""
        self.setup_method()
        N, input_dim, _D = 50, 1, 2
        X = np.random.rand(N, input_dim)
        k = (
            GPy.kern.RBF(input_dim, 0.5, 0.9 * np.ones((1,)))
            + GPy.kern.Bias(input_dim, 0.1)
            + GPy.kern.White(input_dim, 0.05)
            + GPy.kern.Matern32(input_dim)
            + GPy.kern.Matern52(input_dim)
        )
        K = k.K(X)
        Y = np.random.multivariate_normal(np.zeros(N), K, input_dim).T
        m = GPy.models.SparseGPLVM(Y, input_dim, kernel=k)
        assert m.checkgrad()

    def test_BCGPLVM_rbf_bias_white_kern_2D(self):
        """Testing GPLVM with rbf + bias kernel"""
        self.setup_method()
        N, input_dim, _D = 50, 1, 2
        X = np.random.rand(N, input_dim)
        k = (
            GPy.kern.RBF(input_dim, 0.5, 0.9 * np.ones((1,)))
            + GPy.kern.Bias(input_dim, 0.1)
            + GPy.kern.White(input_dim, 0.05)
        )
        K = k.K(X)
        Y = np.random.multivariate_normal(np.zeros(N), K, input_dim).T
        m = GPy.models.BCGPLVM(Y, input_dim, kernel=k)
        assert m.checkgrad()

    def test_GPLVM_rbf_linear_white_kern_2D(self):
        """Testing GPLVM with rbf + bias kernel"""
        self.setup_method()
        N, input_dim, _D = 50, 1, 2
        X = np.random.rand(N, input_dim)
        k = GPy.kern.Linear(input_dim) + GPy.kern.Bias(input_dim, 0.1) + GPy.kern.White(input_dim, 0.05)
        K = k.K(X)
        Y = np.random.multivariate_normal(np.zeros(N), K, input_dim).T
        m = GPy.models.GPLVM(Y, input_dim, init="PCA", kernel=k)
        assert m.checkgrad()

    def test_GP_EP_probit(self):
        self.setup_method()
        N = 20
        Nhalf = int(N / 2)
        X = np.hstack([np.random.normal(5, 2, Nhalf), np.random.normal(10, 2, Nhalf)])[:, None]
        Y = np.hstack([np.ones(Nhalf), np.zeros(Nhalf)])[:, None]
        kernel = GPy.kern.RBF(1)
        m = GPy.models.GPClassification(X, Y, kernel=kernel)
        assert m.checkgrad()

    def test_optimize_restarts_refreshes_ep_sites(self):
        """Best restart hypers must not keep EP sites from a later worse restart (#1109)."""
        self.setup_method()
        np.random.seed(0)
        X = np.append(np.linspace(0, 5, 20), np.linspace(25, 30, 20)).reshape((-1, 1))
        Y = np.where(X > 10, 1.0, 0.0)
        X = (X - X.mean()) / X.std()

        def make_model():
            k = GPy.kern.RBF(1, lengthscale=1.0, variance=1.0)
            k.lengthscale.constrain_bounded(0.001, 1000, warning=False)
            k.variance.constrain_bounded(0.001, 1000, warning=False)
            return GPy.models.GPClassification(X, Y, kernel=k)

        m_once = make_model()
        m_once.optimize(optimizer="lbfgsb", messages=False, max_iters=200)

        m_re = make_model()
        m_re.optimize_restarts(
            num_restarts=2,
            optimizer="lbfgsb",
            verbose=False,
            messages=False,
            max_iters=200,
        )
        f_opts = [o.f_opt for o in m_re.optimization_runs]
        assert min(f_opts) < max(f_opts), "need a worse restart to exercise the bug"

        # Hypers from the best restart; objective after refresh must beat the worse run.
        def _scalar(x):
            return float(np.asarray(x).reshape(-1)[0])

        assert abs(_scalar(m_re.rbf.variance) - _scalar(m_once.rbf.variance)) < 1e-3
        assert abs(_scalar(m_re.rbf.lengthscale) - _scalar(m_once.rbf.lengthscale)) < 1e-3
        assert _scalar(-m_re.log_likelihood()) < max(f_opts) - 1.0

        X_test = np.linspace(X.min(), X.max(), 40)[:, None]
        p_once, _ = m_once.predict(X_test)
        p_re, _ = m_re.predict(X_test)
        # Mismatched EP sites produced ~0.1 mean abs errors; refreshed sites stay close.
        assert np.mean(np.abs(p_once - p_re)) < 0.05

    def test_sparse_EP_DTC_probit(self):
        self.setup_method()
        N = 20
        Nhalf = int(N / 2)
        X = np.hstack([np.random.normal(5, 2, Nhalf), np.random.normal(10, 2, Nhalf)])[:, None]
        Y = np.hstack([np.ones(Nhalf), np.zeros(Nhalf)])[:, None]
        Z = np.linspace(0, 15, 4)[:, None]
        kernel = GPy.kern.RBF(1)
        m = GPy.models.SparseGPClassification(X, Y, kernel=kernel, Z=Z)
        assert m.checkgrad()

    def test_sparse_EP_DTC_probit_uncertain_inputs(self):
        self.setup_method()
        N = 20
        Nhalf = int(N / 2)
        X = np.hstack([np.random.normal(5, 2, Nhalf), np.random.normal(10, 2, Nhalf)])[:, None]
        Y = np.hstack([np.ones(Nhalf), np.zeros(Nhalf)])[:, None]
        Z = np.linspace(0, 15, 4)[:, None]
        X_var = np.random.uniform(0.1, 0.2, X.shape)
        kernel = GPy.kern.RBF(1)
        m = GPy.models.SparseGPClassificationUncertainInput(X, X_var, Y, kernel=kernel, Z=Z)
        assert m.checkgrad()

    def test_multioutput_regression_1D(self):
        self.setup_method()
        X1 = np.random.rand(50, 1) * 8
        X2 = np.random.rand(30, 1) * 5
        np.vstack((X1, X2))
        Y1 = np.sin(X1) + np.random.randn(*X1.shape) * 0.05
        Y2 = -np.sin(X2) + np.random.randn(*X2.shape) * 0.05
        np.vstack((Y1, Y2))

        k1 = GPy.kern.RBF(1)
        m = GPy.models.GPCoregionalizedRegression(X_list=[X1, X2], Y_list=[Y1, Y2], kernel=k1)
        # import ipdb;ipdb.set_trace()
        # m.constrain_fixed('.*rbf_var', 1.)
        assert m.checkgrad()

    def test_multioutput_regression_log_predictive_density(self):
        self.setup_method()
        X1 = np.random.rand(20, 1) * 8
        X2 = np.random.rand(15, 1) * 5
        Y1 = np.sin(X1) + np.random.randn(*X1.shape) * 0.05
        Y2 = -np.sin(X2) + np.random.randn(*X2.shape) * 0.05
        m = GPy.models.GPCoregionalizedRegression(X_list=[X1, X2], Y_list=[Y1, Y2], kernel=GPy.kern.RBF(1))
        m.mixed_noise.Gaussian_noise_0.variance = 0.01
        m.mixed_noise.Gaussian_noise_1.variance = 0.05

        X_test = np.vstack([np.hstack([X1[:3], np.zeros((3, 1))]), np.hstack([X2[:3], np.ones((3, 1))])])
        Y_test = np.vstack([Y1[:3], Y2[:3]])
        Y_metadata = {"output_index": X_test[:, 1:].astype(int)}
        lpd = m.log_predictive_density(X_test, Y_test, Y_metadata=Y_metadata)

        mu, var = m.predict(X_test, Y_metadata=Y_metadata)
        expected = -0.5 * np.log(2 * np.pi * var) - 0.5 * (Y_test - mu) ** 2 / var
        np.testing.assert_allclose(lpd, expected)
        with pytest.raises(ValueError, match="output_index"):
            m.log_predictive_density(X_test, Y_test)

    def test_gp_coregionalized_normalizer(self):
        """normalizer=True on GPCoregionalizedRegression matches manual standardize."""
        np.random.seed(0)
        X1 = np.random.rand(25, 1) * 8
        X2 = np.random.rand(20, 1) * 5
        Y1 = 40 + 5 * np.sin(X1) + np.random.randn(*X1.shape) * 0.1
        Y2 = -20 + 3 * np.cos(X2) + np.random.randn(*X2.shape) * 0.1
        Y = np.vstack([Y1, Y2])
        mu, std = Y.mean(0), Y.std(0)

        m = GPy.models.GPCoregionalizedRegression(
            X_list=[X1, X2], Y_list=[Y1, Y2], kernel=GPy.kern.RBF(1), normalizer=True
        )
        m2 = GPy.models.GPCoregionalizedRegression(
            X_list=[X1, X2],
            Y_list=[(Y1 - mu) / std, (Y2 - mu) / std],
            kernel=GPy.kern.RBF(1),
            normalizer=False,
        )
        m2[:] = m[:]

        X_test = np.vstack(
            [
                np.hstack([X1[:4], np.zeros((4, 1))]),
                np.hstack([X2[:4], np.ones((4, 1))]),
            ]
        )
        Y_metadata = {"output_index": X_test[:, 1:].astype(int)}
        mu1, var1 = m.predict(X_test, Y_metadata=Y_metadata)
        mu2, var2 = m2.predict(X_test, Y_metadata=Y_metadata)
        np.testing.assert_allclose(mu1, (mu2 * std) + mu)
        np.testing.assert_allclose(var1, var2 * std**2)

    def test_gp_coregionalized_predict_list_Xnew(self):
        """predict accepts per-output list Xnew and fills Y_metadata (#1099)."""
        self.setup_method()
        X1 = np.linspace(0, 1, 20)[:, None]
        X2 = np.linspace(0, 1, 15)[:, None]
        Y1 = np.sin(X1)
        Y2 = np.cos(X2)
        m = GPy.models.GPCoregionalizedRegression([X1, X2], [Y1, Y2])
        X_star = np.linspace(0, 1, 5)[:, None]
        mu, var = m.predict([X_star, np.empty((0, 1))])
        assert mu.shape == (5, 1)
        assert var.shape == (5, 1)
        mu_both, _ = m.predict([X_star, X_star])
        assert mu_both.shape == (10, 1)

    def test_gp_coregionalized_set_XY_lists(self):
        """set_XY accepts per-output lists and refreshes output_index metadata."""
        np.random.seed(1)
        X1 = np.random.rand(12, 1) * 4
        X2 = np.random.rand(10, 1) * 3
        Y1 = np.sin(X1)
        Y2 = -np.sin(X2)
        m = GPy.models.GPCoregionalizedRegression(X_list=[X1, X2], Y_list=[Y1, Y2], kernel=GPy.kern.RBF(1))

        X1n = np.random.rand(8, 1) * 4
        X2n = np.random.rand(6, 1) * 3
        Y1n = np.cos(X1n)
        Y2n = -np.cos(X2n)
        m.set_XY([X1n, X2n], [Y1n, Y2n])

        assert m.X.shape[0] == 14
        assert m.Y.shape[0] == 14
        np.testing.assert_array_equal(
            m.output_index.flatten(),
            np.hstack([np.zeros(8), np.ones(6)]),
        )
        np.testing.assert_array_equal(m.Y_metadata["output_index"].flatten(), m.output_index.flatten())
        assert m.checkgrad()

    def test_gp_coregionalized_set_XY_stacked_and_normalizer(self):
        """set_XY with stacked arrays and normalizer rescales Y."""
        np.random.seed(2)
        X1 = np.random.rand(10, 1)
        X2 = np.random.rand(10, 1)
        Y1 = 30 + np.sin(X1)
        Y2 = -10 + np.cos(X2)
        m = GPy.models.GPCoregionalizedRegression(
            X_list=[X1, X2], Y_list=[Y1, Y2], kernel=GPy.kern.RBF(1), normalizer=True
        )
        X_new, Y_new, index = GPy.util.multioutput.build_XY([X1[:5], X2[:7]], [Y1[:5] + 1.0, Y2[:7] - 2.0])
        m.set_XY(X_new, Y_new)
        np.testing.assert_array_equal(m.output_index, index)
        np.testing.assert_allclose(m.Y_normalized.mean(), 0.0, atol=1e-10)
        np.testing.assert_allclose(m.Y_normalized.std(), 1.0, atol=1e-10)

    def test_gp_coregionalized_set_XY_mixed_types_raises(self):
        np.random.seed(3)
        X1 = np.random.rand(5, 1)
        X2 = np.random.rand(5, 1)
        Y1 = np.sin(X1)
        Y2 = -np.sin(X2)
        m = GPy.models.GPCoregionalizedRegression(X_list=[X1, X2], Y_list=[Y1, Y2], kernel=GPy.kern.RBF(1))
        X_stacked, _, _ = GPy.util.multioutput.build_XY([X1, X2], [Y1, Y2])
        with pytest.raises(TypeError, match="list"):
            m.set_XY(X_stacked, [Y1, Y2])
        with pytest.raises(TypeError, match="list"):
            m.set_XY([X1, X2], np.vstack([Y1, Y2]))

    def test_build_XY_mismatched_lists_raise(self):
        """Clear errors when X_list/Y_list lengths or row counts disagree (#942)."""
        X = np.random.randn(20, 2)
        Ys = [np.random.randn(20, 1) for _ in range(4)]
        with pytest.raises(ValueError, match="len\\(X_list\\)"):
            GPy.util.multioutput.build_XY([X], Ys)
        with pytest.raises(ValueError, match="per-output row counts"):
            GPy.util.multioutput.build_XY([X, X[:10]], [np.random.randn(20, 1), np.random.randn(20, 1)])

    def test_gp_coregionalized_set_XY_one_sided_lists(self):
        """Same-size one-sided list updates work; resizing one side alone raises."""
        np.random.seed(5)
        X1 = np.random.rand(6, 1)
        X2 = np.random.rand(6, 1)
        Y1 = np.sin(X1)
        Y2 = -np.sin(X2)
        m = GPy.models.GPCoregionalizedRegression(X_list=[X1, X2], Y_list=[Y1, Y2], kernel=GPy.kern.RBF(1))
        X1b = X1 + 0.1
        X2b = X2 - 0.1
        m.set_XY(X=[X1b, X2b])
        np.testing.assert_allclose(m.X[:, :1], np.vstack([X1b, X2b]))
        np.testing.assert_array_equal(m.output_index.flatten(), np.hstack([np.zeros(6), np.ones(6)]))

        Y1b = Y1 + 1.0
        Y2b = Y2 - 1.0
        m.set_XY(Y=[Y1b, Y2b])
        np.testing.assert_allclose(np.asarray(m.Y), np.vstack([Y1b, Y2b]))

        with pytest.raises(ValueError, match="same number of rows"):
            m.set_XY(X=[X1[:4], X2[:3]])
        with pytest.raises(ValueError, match="same number of rows"):
            m.set_XY(Y=[Y1[:5], Y2[:4]])

    def test_sparse_gp_coregionalized_normalizer_and_set_XY(self):
        """Sparse coregionalized gets normalizer and list set_XY."""
        np.random.seed(4)
        X1 = np.random.rand(40, 1) * 8
        X2 = np.random.rand(30, 1) * 5
        Y1 = 15 + np.sin(X1) + np.random.randn(*X1.shape) * 0.05
        Y2 = -8 + np.cos(X2) + np.random.randn(*X2.shape) * 0.05
        m = GPy.models.SparseGPCoregionalizedRegression(
            X_list=[X1, X2],
            Y_list=[Y1, Y2],
            kernel=GPy.kern.RBF(1),
            num_inducing=5,
            normalizer=True,
        )
        assert m.normalizer is not None
        np.testing.assert_allclose(m.Y_normalized.mean(), 0.0, atol=1e-10)

        m.set_XY([X1[:20], X2[:15]], [Y1[:20], Y2[:15]])
        assert m.X.shape[0] == 35
        np.testing.assert_array_equal(
            m.Y_metadata["output_index"].flatten(),
            np.hstack([np.zeros(20), np.ones(15)]),
        )

    def test_simple_MultivariateGaussian_prior(self):
        self.setup_method()
        X = np.random.multivariate_normal([1, 5], np.diag([0.5, 0.3]), (100, 1)).reshape(100, 2)
        Y = X + np.random.randn(100, 2) * 0.05
        kernel = GPy.kern.RBF(input_dim=2, variance=1, lengthscale=1, ARD=True)
        kernel.unconstrain()
        kernel.variance.set_prior(GPy.priors.Gaussian(150, 5))
        kernel.lengthscale.set_prior(GPy.priors.MultivariateGaussian(np.array([20, 20]), np.diag([5, 5])))
        m = GPy.models.GPRegression(X, Y, kernel=kernel)
        m.optimize()
        print(m.kern.variance)
        print(m.kern.lengthscale)

    def test_simple_MultivariateGaussian_prior_matrixmean(self):
        self.setup_method()
        X = np.random.multivariate_normal([1, 5], np.diag([0.5, 0.3]), (100, 1)).reshape(100, 2)
        Y = X + np.random.randn(100, 2) * 0.05
        kernel = GPy.kern.RBF(input_dim=2, variance=1, lengthscale=1, ARD=True)
        kernel.unconstrain()
        kernel.variance.set_prior(GPy.priors.Gaussian(150, 5))
        kernel.lengthscale.set_prior(GPy.priors.MultivariateGaussian(np.array([[20, 20]]), np.diag([5, 5])))
        m = GPy.models.GPRegression(X, Y, kernel=kernel)
        m.optimize()
        print(m.kern.variance)
        print(m.kern.lengthscale)

    def test_multioutput_sparse_regression_1D(self):
        self.setup_method()
        X1 = np.random.rand(500, 1) * 8
        X2 = np.random.rand(300, 1) * 5
        np.vstack((X1, X2))
        Y1 = np.sin(X1) + np.random.randn(*X1.shape) * 0.05
        Y2 = -np.sin(X2) + np.random.randn(*X2.shape) * 0.05
        np.vstack((Y1, Y2))

        k1 = GPy.kern.RBF(1)
        m = GPy.models.SparseGPCoregionalizedRegression(X_list=[X1, X2], Y_list=[Y1, Y2], kernel=k1)
        assert m.checkgrad()

    def test_gp_heteroscedastic_regression(self):
        self.setup_method()
        num_obs = 25
        X = np.random.randint(0, 140, num_obs)
        X = X[:, None]
        Y = 25.0 + np.sin(X / 20.0) * 2.0 + np.random.rand(num_obs)[:, None]
        kern = GPy.kern.Bias(1) + GPy.kern.RBF(1)
        m = GPy.models.GPHeteroscedasticRegression(X, Y, kern)
        assert m.checkgrad()

    def test_gp_heteroscedastic_mean_function(self):
        """GPHeteroscedasticRegression accepts mean_function like GPRegression (#875)."""
        self.setup_method()
        np.random.seed(0)
        X = np.linspace(0, 1, 20)[:, None]
        Y = 2.0 * X + 0.1 * np.random.randn(20, 1)
        mean_function = GPy.mappings.Linear(1, 1)
        mean_function.A[:] = 1.5
        m = GPy.models.GPHeteroscedasticRegression(X, Y, mean_function=mean_function)
        assert m.mean_function is mean_function
        assert m.checkgrad()
        mu, var = m.predict(X)
        assert mu.shape == (20, 1)
        assert np.all(np.isfinite(mu))
        assert np.all(np.isfinite(var))
        # Mean contribution is present in the predictive mean
        mu0, _ = GPy.models.GPHeteroscedasticRegression(X, Y).predict(X)
        assert np.linalg.norm(mu - mu0) > 1e-3

    def test_gp_heteroscedastic_set_XY_resize(self):
        """set_XY with a new data size refreshes per-point noise (#959, #858)."""
        self.setup_method()
        np.random.seed(0)
        X = np.linspace(0, 1, 30)[:, None]
        Y = np.sin(X) + 0.05 * np.random.randn(30, 1)
        m = GPy.models.GPHeteroscedasticRegression(X, Y)
        m.optimize(max_iters=20)
        X2, Y2 = X[:10], Y[:10]
        m.set_XY(X2, Y2)
        assert m.X.shape[0] == 10
        assert m.Y.shape[0] == 10
        assert m.Y_metadata["output_index"].shape[0] == 10
        assert m.likelihood.variance.shape[0] == 10
        mu, var = m.predict(X2)
        assert mu.shape == (10, 1)
        assert np.all(np.isfinite(mu))
        assert np.all(np.isfinite(var))
        # Grow again with an explicit noise vector
        X3 = np.linspace(0, 1, 15)[:, None]
        Y3 = np.cos(X3)
        noise = 0.2 * np.ones((15, 1))
        m.set_XY(X3, Y3, Y_metadata={"output_index": np.arange(15)[:, None]})
        m.likelihood.resize_for_data(15, variance=noise)
        assert m.likelihood.variance.shape[0] == 15
        np.testing.assert_allclose(m.likelihood.variance.values, noise)

    def test_sparse_gp_heteroscedastic_regression(self):
        self.setup_method()
        num_obs = 25
        X = np.random.randint(0, 140, num_obs)
        X = X[:, None]
        Y = 25.0 + np.sin(X / 20.0) * 2.0 + np.random.rand(num_obs)[:, None]
        kern = GPy.kern.Bias(1) + GPy.kern.RBF(1)
        Y_metadata = {"output_index": np.arange(num_obs)[:, None]}
        noise_terms = np.unique(Y_metadata["output_index"].flatten())
        likelihoods_list = [GPy.likelihoods.Gaussian(name=f"Gaussian_noise_{j}") for j in noise_terms]
        likelihood = GPy.likelihoods.MixedNoise(likelihoods_list=likelihoods_list)
        m = GPy.core.SparseGP(
            X,
            Y,
            X[np.random.choice(num_obs, 10)],
            kern,
            likelihood,
            inference_method=GPy.inference.latent_function_inference.VarDTC(),
            Y_metadata=Y_metadata,
        )
        assert m.checkgrad()

    def test_gp_kronecker_gaussian(self):
        self.setup_method()
        np.random.seed(0)
        N1, N2 = 30, 20
        X1 = np.random.randn(N1, 1)
        X2 = np.random.randn(N2, 1)
        X1.sort(0)
        X2.sort(0)
        k1 = GPy.kern.RBF(1)  # + GPy.kern.White(1)
        k2 = GPy.kern.RBF(1)  # + GPy.kern.White(1)
        Y = np.random.randn(N1, N2)
        Y = Y - Y.mean(0)
        Y = Y / Y.std(0)
        m = GPy.models.GPKroneckerGaussianRegression(X1, X2, Y, k1, k2)

        # build the model the dumb way
        assert N1 * N2 < 1000, "too much data for standard GPs!"
        yy, xx = np.meshgrid(X2, X1)
        Xgrid = np.vstack((xx.flatten(order="F"), yy.flatten(order="F"))).T
        kg = GPy.kern.RBF(1, active_dims=[0]) * GPy.kern.RBF(1, active_dims=[1])
        mm = GPy.models.GPRegression(Xgrid, Y.reshape(-1, 1, order="F"), kernel=kg)

        m.randomize()
        mm[:] = m[:]
        assert np.allclose(m.log_likelihood(), mm.log_likelihood())
        assert np.allclose(m.gradient, mm.gradient)
        X1test = np.random.randn(100, 1)
        X2test = np.random.randn(100, 1)
        mean1, var1 = m.predict(X1test, X2test)
        yy, xx = np.meshgrid(X2test, X1test)
        Xgrid = np.vstack((xx.flatten(order="F"), yy.flatten(order="F"))).T
        mean2, var2 = mm.predict(Xgrid)
        assert np.allclose(mean1, mean2)
        assert np.allclose(var1, var2)

    def test_gp_VGPC(self):
        self.setup_method()
        np.random.seed(10)
        num_obs = 25
        X = np.random.randint(0, 140, num_obs)
        X = X[:, None]
        Y = 25.0 + np.sin(X / 20.0) * 2.0 + np.random.rand(num_obs)[:, None]
        kern = GPy.kern.Bias(1) + GPy.kern.RBF(1)
        lik = GPy.likelihoods.Gaussian()
        m = GPy.models.GPVariationalGaussianApproximation(X, Y, kernel=kern, likelihood=lik)
        m.randomize()
        assert m.checkgrad()

    def test_ssgplvm(self):
        from GPy import kern
        from GPy.models import SSGPLVM
        from GPy.examples.dimensionality_reduction import _simulate_matern

        self.setup_method()

        np.random.seed(10)
        D1, D2, D3, N, num_inducing, Q = 13, 5, 8, 45, 3, 9
        _, _, Ylist = _simulate_matern(D1, D2, D3, N, num_inducing, False)
        Y = Ylist[0]
        k = kern.Linear(Q, ARD=True)  # + kern.white(Q, _np.exp(-2)) # + kern.bias(Q)
        # k = kern.RBF(Q, ARD=True, lengthscale=10.)
        m = SSGPLVM(Y, Q, init="rand", num_inducing=num_inducing, kernel=k, group_spike=True)
        m.randomize()
        assert m.checkgrad()

    def test_multiout_regression(self):
        np.random.seed(0)
        import GPy

        self.setup_method()

        N = 10
        N_train = 5
        D = 4
        noise_var = 0.3

        k = GPy.kern.RBF(1, lengthscale=0.1)
        x = np.random.rand(N, 1)
        cov = k.K(x)

        k_r = GPy.kern.RBF(2, lengthscale=0.4)
        x_r = np.random.rand(D, 2)
        cov_r = k_r.K(x_r)

        cov_all = np.kron(cov_r, cov)
        L = GPy.util.linalg.jitchol(cov_all)

        y_latent = L.dot(np.random.randn(N * D)).reshape(D, N).T

        x[N_train:]
        y_latent[N_train:]
        x = x[:N_train]
        y = y_latent[:N_train] + np.random.randn(N_train, D) * np.sqrt(noise_var)

        Mr = D
        Mc = x.shape[0]
        Qr = 5
        x.shape[1]

        m_mr = GPy.models.GPMultioutRegression(
            x,
            y,
            Xr_dim=Qr,
            kernel_row=GPy.kern.RBF(Qr, ARD=True),
            num_inducing=(Mc, Mr),
            init="GP",
        )
        m_mr.optimize_auto(max_iters=1)
        m_mr.randomize()
        assert m_mr.checkgrad()

        m_mr = GPy.models.GPMultioutRegression(
            x,
            y,
            Xr_dim=Qr,
            kernel_row=GPy.kern.RBF(Qr, ARD=True),
            num_inducing=(Mc, Mr),
            init="rand",
        )
        m_mr.optimize_auto(max_iters=1)
        m_mr.randomize()
        assert m_mr.checkgrad()

    def test_multiout_regression_default_inducing_caps_Mr(self):
        """Mr > D must not leave qU_var_r_diag at the wrong size (#733)."""
        import warnings

        self.setup_method()
        np.random.seed(0)
        X = np.random.randn(20, 2)
        Y = np.random.randn(20, 4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m = GPy.models.GPMultioutRegression(X, Y, Xr_dim=3, num_inducing=(10, 10), init="rand")
        assert any("#733" in str(w.message) for w in caught)
        assert m.Z_row.shape[0] == 4
        assert m.qU_var_r_W.shape[0] == 4
        assert m.qU_var_r_diag.shape[0] == 4
        assert m.qU_mean.shape == (m.Z.shape[0], 4)
        assert np.isfinite(m.log_likelihood())

    def test_multiout_regression_md(self):
        import GPy

        np.random.seed(0)

        self.setup_method()

        N = 20
        N_train = 5
        D = 8
        noise_var = 0.3

        k = GPy.kern.RBF(1, lengthscale=0.1)
        x_raw = np.random.rand(N * D, 1)

        # dimension assignment
        D_list = []
        for _i in range(2):
            while True:
                D_sub_list = []
                ratios = []
                r_p = 0.0
                for _j in range(3):
                    ratios.append(np.random.rand() * (1 - r_p) + r_p)
                    D_sub_list.append(int((ratios[-1] - r_p) * 4 * N_train))
                    r_p = ratios[-1]
                D_sub_list.append(4 * N_train - np.sum(D_sub_list))
                if (np.array(D_sub_list) != 0).all():
                    D_list.extend([a + N - N_train for a in D_sub_list])
                    break

        cov = k.K(x_raw)

        k_r = GPy.kern.RBF(2, lengthscale=0.4)
        x_r = np.random.rand(D, 2)
        cov_r = k_r.K(x_r)

        cov_all = np.repeat(np.repeat(cov_r, D_list, axis=0), D_list, axis=1) * cov
        L = GPy.util.linalg.jitchol(cov_all)

        y_latent = L.dot(np.random.randn(N * D))

        x = np.zeros((D * N_train,))
        y = np.zeros((D * N_train,))
        x_test = np.zeros((D * (N - N_train),))
        y_test = np.zeros((D * (N - N_train),))
        indexD = np.zeros((D * N_train), dtype=int)
        indexD_test = np.zeros((D * (N - N_train)), dtype=int)

        offset_all = 0
        offset_train = 0
        offset_test = 0
        for i in range(D):
            D_test = N - N_train
            D_train = D_list[i] - N + N_train
            y[offset_train : offset_train + D_train] = y_latent[offset_all : offset_all + D_train]
            x[offset_train : offset_train + D_train] = x_raw[offset_all : offset_all + D_train, 0]
            y_test[offset_test : offset_test + D_test] = y_latent[offset_all + D_train : offset_all + D_train + D_test]
            x_test[offset_test : offset_test + D_test] = x_raw[offset_all + D_train : offset_all + D_train + D_test, 0]
            indexD[offset_train : offset_train + D_train] = i
            indexD_test[offset_test : offset_test + D_test] = i
            offset_train += D_train
            offset_test += D_test
            offset_all += D_train + D_test

        y.copy()
        y += np.random.randn(*y.shape) * np.sqrt(noise_var)
        x_flat = x.flatten()[:, None]
        y_flat = y.flatten()[:, None]

        Mr, Mc, Qr, _Qc = 4, 3, 2, 1

        m = GPy.models.GPMultioutRegressionMD(
            x_flat,
            y_flat,
            indexD,
            Xr_dim=Qr,
            kernel_row=GPy.kern.RBF(Qr, ARD=False),
            num_inducing=(Mc, Mr),
        )
        m.optimize_auto(max_iters=1)
        m.randomize()
        assert m.checkgrad()

        m = GPy.models.GPMultioutRegressionMD(
            x_flat,
            y_flat,
            indexD,
            Xr_dim=Qr,
            kernel_row=GPy.kern.RBF(Qr, ARD=False),
            num_inducing=(Mc, Mr),
            init="rand",
        )
        m.optimize_auto(max_iters=1)
        m.randomize()
        assert m.checkgrad()

    def test_posterior_covariance(self):
        self.setup_method()

        k = GPy.kern.Poly(2, order=1)
        X1 = np.array([[-2, 2], [-1, 1]])
        X2 = np.array([[2, 3], [-1, 3]])
        Y = np.array([[1], [2]])
        m = GPy.models.GPRegression(X1, Y, kernel=k)

        result = m._raw_posterior_covariance_between_points(X1, X2)
        expected = np.array([[0.4, 2.2], [1.0, 1.0]]) / 3.0

        assert np.allclose(result, expected)

    def test_posterior_covariance_missing_data(self):
        self.setup_method()

        Q = 4
        k = GPy.kern.Linear(Q, ARD=True)
        m = _create_missing_data_model(k, Q)

        with pytest.raises(RuntimeError):
            m._raw_posterior_covariance_between_points(np.array([[1], [2]]), np.array([[3], [4]]))

    def test_multioutput_model_with_ep(self):
        self.setup_method()

        f = lambda x: np.sin(x) + 0.1 * (x - 2.0) ** 2 - 0.005 * x**3
        fd = lambda x: np.cos(x) + 0.2 * (x - 2.0) - 0.015 * x**2
        N = 10
        sigma = 0.05
        x = np.array([np.linspace(1, 10, N)]).T
        y = f(x) + np.array(sigma * np.random.normal(0, 1, (N, 1)))

        M = 7
        xd = np.array([np.linspace(2, 8, M)]).T
        yd = 2 * (fd(xd) > 0) - 1

        # squared exponential kernel:
        se = GPy.kern.RBF(input_dim=1, lengthscale=1.5, variance=0.2)
        # We need to generate separate kernel for the derivative observations and give the created kernel as an input:
        se_der = GPy.kern.DiffKern(se, 0)

        # Then
        gauss = GPy.likelihoods.Gaussian(variance=sigma**2)
        probit = GPy.likelihoods.Binomial(gp_link=GPy.likelihoods.link_functions.ScaledProbit(nu=100))

        # Then create the model, we give everything in lists
        m = GPy.models.MultioutputGP(
            X_list=[x, xd],
            Y_list=[y, yd],
            kernel_list=[se, se_der],
            likelihood_list=[gauss, probit],
            inference_method=GPy.inference.latent_function_inference.EP(ep_mode="nested"),
        )

        assert m.checkgrad()

    def test_predictive_gradients_with_normalizer(self):
        """
        Check that model.predictive_gradients returns the gradients of
        model.predict when normalizer=True
        """
        self.setup_method()

        N, M, Q = 10, 15, 3
        X = np.random.rand(M, Q)
        Y = np.random.rand(M, 1)
        x = np.random.rand(N, Q)
        model = GPy.models.GPRegression(X=X, Y=Y, normalizer=True)
        from GPy.models import GradientChecker

        gm = GradientChecker(
            lambda x: model.predict(x)[0],
            lambda x: model.predictive_gradients(x)[0],
            x,
            "x",
        )
        gc = GradientChecker(
            lambda x: model.predict(x)[1],
            lambda x: model.predictive_gradients(x)[1],
            x,
            "x",
        )
        assert gm.checkgrad()
        assert gc.checkgrad()

    def test_predictive_gradients_with_mean_function(self):
        """
        Check that model.predictive_gradients includes the gradient of the
        mean function, which model.predict adds to the mean
        """
        self.setup_method()

        N, M, Q = 10, 15, 3
        X = np.random.rand(M, Q)
        Y = np.random.rand(M, 1)
        x = np.random.rand(N, Q)
        mean_function = GPy.mappings.Linear(Q, 1)
        mean_function.A[:] = np.random.randn(Q, 1)
        model = GPy.models.GPRegression(X=X, Y=Y, mean_function=mean_function)
        from GPy.models import GradientChecker

        gm = GradientChecker(
            lambda x: model.predict(x)[0],
            lambda x: model.predictive_gradients(x)[0],
            x,
            "x",
        )
        assert gm.checkgrad()

    def test_posterior_covariance_between_points_with_normalizer(self):
        """
        Check that model.posterior_covariance_between_points returns
        the covariance from model.predict when normalizer=True
        """
        self.setup_method()

        np.random.seed(3)
        _N, M, Q = 10, 15, 3
        X = np.random.rand(M, Q)
        Y = np.random.rand(M, 1)
        x = np.random.rand(2, Q)
        model = GPy.models.GPRegression(X=X, Y=Y, normalizer=True)

        c1 = model.posterior_covariance_between_points(x, x)
        c2 = model.predict(x, full_cov=True)[1]
        np.testing.assert_allclose(c1, c2)


class TestGradientMultioutputGPModel:
    def setup_method(self):
        np.random.seed(20260724)
        # standard test function
        self.period = 3
        self.w = 2 * np.pi / self.period
        self.f = lambda x: np.sum(np.square(np.sin(self.w * x)), axis=1)
        self.df = lambda x: self.w * np.sin(2 * self.w * x)

        self.noise_std = 1e-2

        self.bounds = (-self.period, self.period)

        self.train_points = 5
        self.test_points = 25

    def approximate_predictive_gradients(self, model, x_test, D, step=1e-6):
        """
        Approximates gradients of predicted posterior means and variances.

        This function is used as the frameworks for GradientChecker and
        MultioutputGP do not easily combine when checking gradients of predicted
        partial derivative posteriors.
        """

        dmdx_aprx = np.zeros((x_test.shape[0] * (D + 1), D))
        dvdx_aprx = np.zeros((x_test.shape[0] * (D + 1), D))

        for d in range(D):
            x_over = x_test.copy()
            x_over[:, d] += step
            x_undr = x_test.copy()
            x_undr[:, d] -= step

            m_over, v_over = model.predict([x_over] * (D + 1))
            m_undr, v_undr = model.predict([x_undr] * (D + 1))

            dmdx_aprx[:, d, None] = (m_over - m_undr) / (2 * step)
            dvdx_aprx[:, d, None] = (v_over - v_undr) / (2 * step)

        return dmdx_aprx, dvdx_aprx

    def check_model(self, kern):
        """
        Checks predictions, hyperparameter gradients, and gradients of predicted
        posterior means and variances for MultioutputGP models that incorporate
        observed latent function gradient information.
        """

        D = kern.input_dim

        X_list = []
        Y_list = []
        for i in range(D + 1):
            # sample inputs for either latent function or partial derivatives
            X_i = np.random.uniform(*self.bounds, size=(self.train_points, D))
            # output of latent function or partial derivatives
            Y_i = (self.f(X_i) if (i == 0) else self.df(X_i)[:, i - 1])[:, None]
            # noisy observations
            Y_i += np.random.normal(scale=self.noise_std, size=Y_i.shape)

            X_list.append(X_i)
            Y_list.append(Y_i)

        # the kernel is accompanied with derivative kernels, one for each dimension
        kernel_list = [kern] + [GPy.kern.DiffKern(kern, d) for d in range(D)]

        # create model and check its hyperparameter gradient
        likelihood_list = [GPy.likelihoods.Gaussian(variance=self.noise_std**2)] * (D + 1)
        model = GPy.models.MultioutputGP(X_list, Y_list, kernel_list, likelihood_list)
        model.likelihood.constrain_fixed()
        assert model.checkgrad(step=1e-3)

        # optimize the model, and check its hyperparameter gradient again
        model.optimize()
        assert model.checkgrad(step=1e-3)

        # check predictions
        np.testing.assert_allclose(model.predict(X_list)[0], model.Y, atol=3 * self.noise_std)

        # test inputs for checking predictive gradients
        x_test = np.random.uniform(*self.bounds, size=(self.test_points, D))

        # predictive gradients
        dmdx, dvdx = model.predictive_gradients([x_test] * (D + 1))
        # approximated predictive gradients
        dmdx_aprx, dvdx_aprx = self.approximate_predictive_gradients(model, x_test, D, step=1e-3)
        # check predictive gradients
        np.testing.assert_allclose(dmdx, dmdx_aprx, atol=3 * self.noise_std)
        np.testing.assert_allclose(dvdx, dvdx_aprx, atol=3 * self.noise_std)

    def test_MultioutputGP_gradobs_RBF(self):
        """
        Testing gradient observing MultioutputGP model with an RBF kernel.
        """
        self.setup_method()
        for D in range(1, 4):
            kern = GPy.kern.RBF(input_dim=D)
            kern.randomize()
            self.check_model(kern)

    def test_MultioutputGP_gradobs_RBF_ARD(self):
        """
        Testing gradient observing MultioutputGP model with an RBF (ARD) kernel.
        """
        self.setup_method()
        for D in range(1, 4):
            kern = GPy.kern.RBF(input_dim=D, ARD=True)
            kern.randomize()
            self.check_model(kern)

    def test_MultioutputGP_gradobs_StdP(self):
        """
        Testing gradient observing MultioutputGP model with a StdP kernel.
        """
        self.setup_method()
        for D in range(1, 4):
            kern = GPy.kern.StdPeriodic(input_dim=D, period=self.period)
            kern.period.constrain_fixed()
            kern.randomize()
            self.check_model(kern)

    def test_MultioutputGP_gradobs_StdP_ARD(self):
        """
        Testing gradient observing MultioutputGP model with a StdP (ARD) kernel.
        """
        self.setup_method()
        for D in range(1, 4):
            kern = GPy.kern.StdPeriodic(input_dim=D, period=[self.period] * D, ARD1=True, ARD2=True)
            kern.period.constrain_fixed()
            kern.randomize()
            self.check_model(kern)

    def test_MultioutputGP_gradobs_prod_RBF(self):
        """
        Testing gradient observing MultioutputGP model with several RBF kernels.
        """
        self.setup_method()
        for D in range(2, 4):
            kerns = [GPy.kern.RBF(input_dim=1) for d in range(D)]
            kern = reduce(lambda k0, k1: k0 * k1, kerns)
            kern.randomize()
            self.check_model(kern)

    def test_MultioutputGP_gradobs_prod_StdP(self):
        """
        Testing gradient observing MultioutputGP model with several StdP kernels.
        """
        self.setup_method()
        for D in range(2, 4):
            kerns = [GPy.kern.StdPeriodic(input_dim=1, period=self.period) for d in range(D)]
            kern = reduce(lambda k0, k1: k0 * k1, kerns)
            [k.period.constrain_fixed() for k in kern.parts]
            kern.randomize()
            self.check_model(kern)

    def test_MultioutputGP_gradobs_prod_mix(self):
        """
        Testing gradient observing MultioutputGP model with a mix of kernel types.
        """
        self.setup_method()
        for D in range(2, 4):
            kerns = []
            for d in range(D):
                if d % 2 == 0:
                    k = GPy.kern.RBF(input_dim=1)
                else:
                    k = GPy.kern.StdPeriodic(input_dim=1, period=self.period)
                    k.period.constrain_fixed()
                kerns.append(k)
            kern = reduce(lambda k0, k1: k0 * k1, kerns)
            kern.randomize()
            self.check_model(kern)


def _create_missing_data_model(kernel, Q):
    D1, D2, D3, N, num_inducing = 13, 5, 8, 400, 3
    _, _, Ylist = GPy.examples.dimensionality_reduction._simulate_matern(D1, D2, D3, N, num_inducing, False)
    Y = Ylist[0]

    inan = np.random.binomial(1, 0.9, size=Y.shape).astype(bool)  # 80% missing data
    Ymissing = Y.copy()
    Ymissing[inan] = np.nan

    m = GPy.models.bayesian_gplvm_minibatch.BayesianGPLVMMiniBatch(
        Ymissing,
        Q,
        init="random",
        num_inducing=num_inducing,
        kernel=kernel,
        missing_data=True,
    )

    return m


if __name__ == "__main__":
    pytest.main([__file__])
