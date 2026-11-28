# Copyright (c) 2015, James Hensman
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np
import GPy


class TestMF:
    def test_simple_mean_function(self):
        """
        The simplest possible mean function. No parameters, just a simple Sinusoid.
        """
        # create  simple mean function
        mf = GPy.core.Mapping(1, 1)
        mf.f = np.sin
        mf.update_gradients = lambda a, b: None

        X = np.linspace(0, 10, 50).reshape(-1, 1)
        Y = np.sin(X) + 0.5 * np.cos(3 * X) + 0.1 * np.random.randn(*X.shape)

        k = GPy.kern.RBF(1)
        lik = GPy.likelihoods.Gaussian()
        m = GPy.core.GP(X, Y, kernel=k, likelihood=lik, mean_function=mf)
        assert m.checkgrad()

    def test_parametric_mean_function(self):
        """
        A linear mean function with parameters that we'll learn alongside the kernel
        """

        X = np.linspace(-1, 10, 50).reshape(-1, 1)

        Y = 3 - np.abs(X - 6)
        Y += 0.5 * np.cos(3 * X) + 0.3 * np.random.randn(*X.shape)

        mf = GPy.mappings.PiecewiseLinear(1, 1, [-1, 1], [9, 2])

        k = GPy.kern.RBF(1)
        lik = GPy.likelihoods.Gaussian()
        m = GPy.core.GP(X, Y, kernel=k, likelihood=lik, mean_function=mf)
        assert m.checkgrad()

    def test_piecewise_linear_at_breaks_and_gradients_X(self):
        """
        The piecewise linear mapping takes its values at the breaks, and
        gradients_X accepts the (N, 1) arrays used by predictive_gradients
        """
        mf = GPy.mappings.PiecewiseLinear(1, 1, [0.0, 1.0], [0.5, 2.0])
        X = np.array([[-1.0], [0.5], [1.0], [2.0], [3.0]])
        np.testing.assert_allclose(mf.f(X), np.array([[-1.5], [0.0], [1.0 / 3.0], [1.0], [2.0]]))

        X = np.array([[-1.0], [0.7], [1.3], [2.5]])
        dL_dF = np.array([[0.3], [-1.2], [0.8], [2.0]])
        eps = 1e-6
        numerical = (mf.f(X + eps) - mf.f(X - eps)) / (2 * eps) * dL_dF
        np.testing.assert_allclose(mf.gradients_X(dL_dF, X), numerical, rtol=1e-6)

    def test_parametric_mean_function_composition(self):
        """
        A linear mean function with parameters that we'll learn alongside the kernel
        """

        X = np.linspace(0, 10, 50).reshape(-1, 1)
        Y = np.sin(X) + 0.5 * np.cos(3 * X) + 0.1 * np.random.randn(*X.shape) + 3 * X

        mf = GPy.mappings.Compound(
            GPy.mappings.Linear(1, 1),
            GPy.mappings.Kernel(1, 1, np.random.normal(0, 1, (1, 1)), GPy.kern.RBF(1)),
        )

        k = GPy.kern.RBF(1)
        lik = GPy.likelihoods.Gaussian()
        m = GPy.core.GP(X, Y, kernel=k, likelihood=lik, mean_function=mf)
        assert m.checkgrad()

    def test_parametric_mean_function_additive(self):
        """
        A linear mean function with parameters that we'll learn alongside the kernel
        """

        X = np.linspace(0, 10, 50).reshape(-1, 1)
        Y = np.sin(X) + 0.5 * np.cos(3 * X) + 0.1 * np.random.randn(*X.shape) + 3 * X

        mf = GPy.mappings.Additive(
            GPy.mappings.Constant(1, 1, 3),
            GPy.mappings.Additive(GPy.mappings.MLP(1, 1), GPy.mappings.Identity(1, 1)),
        )

        k = GPy.kern.RBF(1)
        lik = GPy.likelihoods.Gaussian()
        m = GPy.core.GP(X, Y, kernel=k, likelihood=lik, mean_function=mf)
        assert m.checkgrad()

    def test_svgp_mean_function(self):
        # an instance of the SVIGOP with a men function
        X = np.linspace(0, 10, 500).reshape(-1, 1)
        Y = np.sin(X) + 0.5 * np.cos(3 * X) + 0.1 * np.random.randn(*X.shape)
        Y = np.where(Y > 0, 1, 0)  # make aclassificatino problem

        mf = GPy.mappings.Linear(1, 1)
        Z = np.linspace(0, 10, 50).reshape(-1, 1)
        lik = GPy.likelihoods.Bernoulli()
        k = GPy.kern.RBF(1) + GPy.kern.White(1, 1e-4)
        m = GPy.core.SVGP(X, Y, Z=Z, kernel=k, likelihood=lik, mean_function=mf)
        assert m.checkgrad()


class TestSparseMeanFunctionGradient:
    """Mean-function gradients of VarDTC must be correct for any noise variance.

    Regression test for GitHub issue #1343: dL_dm was only correct when the
    Gaussian noise variance was 1.
    """

    @staticmethod
    def _build(noise_var, mean_function, input_dim=1, output_dim=1):
        rng = np.random.RandomState(0)
        N, M = 30, 8
        X = rng.uniform(-2, 2, (N, input_dim))
        Y = X.dot(rng.randn(input_dim, output_dim)) + 0.3 + 0.1 * rng.randn(N, output_dim)
        Z = rng.uniform(-2, 2, (M, input_dim))
        m = GPy.models.SparseGPRegression(
            X, Y, Z=Z, kernel=GPy.kern.RBF(input_dim), mean_function=mean_function
        )
        m.likelihood.variance = noise_var
        m.inducing_inputs.fix()
        return m

    def _check(self, noise_var, mean_function, **kwargs):
        """Compare analytic and central finite-difference gradients of the
        mean-function parameters (deterministic, unlike randomised checkgrad)."""
        m = self._build(noise_var, mean_function, **kwargs)
        names = m.parameter_names_flat(include_fixed=True)
        idx = [i for i, n in enumerate(names) if "map" in n]
        assert idx, names
        analytic = m.gradient.copy()
        p0 = m.param_array.copy()
        h = 1e-6
        for i in idx:
            m.param_array[:] = p0
            m.param_array[i] = p0[i] + h
            m._trigger_params_changed()
            lp = np.asarray(m.log_likelihood()).item()
            m.param_array[i] = p0[i] - h
            m._trigger_params_changed()
            lm = np.asarray(m.log_likelihood()).item()
            fd = (lp - lm) / (2 * h)
            np.testing.assert_allclose(analytic[i], fd, rtol=1e-4, atol=1e-6, err_msg=names[i])
        m.param_array[:] = p0
        m._trigger_params_changed()

    def test_constant_noise_variances(self):
        for noise_var in [1.0, 0.1, 0.01]:
            self._check(noise_var, GPy.mappings.Constant(1, 1, value=0.2))

    def test_linear_noise_variances(self):
        for noise_var in [1.0, 0.1, 0.01]:
            self._check(noise_var, GPy.mappings.Linear(1, 1))

    def test_additive_multioutput(self):
        for noise_var in [0.1, 0.01]:
            mf = GPy.mappings.Additive(
                GPy.mappings.Linear(2, 2), GPy.mappings.Constant(2, 2, value=0.2)
            )
            self._check(noise_var, mf, input_dim=2, output_dim=2)
