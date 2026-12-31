# Copyright (c) 2012, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
import pytest
import numpy as np
import GPy
from GPy.core.parameterization.priors import (
    Gaussian,
    Uniform,
    LogGaussian,
    MultivariateGaussian,
    Gamma,
    InverseGamma,
    HalfT,
    Exponential,
    StudentT,
)


class TestPrior:
    def test_studentT(self):
        xmin, xmax = 1, 2.5 * np.pi
        b, C, _SNR = 1, 0, 0.1
        X = np.linspace(xmin, xmax, 500)
        y = b * X + C + 1 * np.sin(X)
        y += 0.05 * np.random.randn(len(X))
        X, y = X[:, None], y[:, None]
        studentT = GPy.priors.StudentT(1, 2, 4)

        m = GPy.models.SparseGPRegression(X, y)
        m.Z.set_prior(studentT)

        # setting a StudentT prior on non-negative parameters
        # should raise an assertionerror.

        with pytest.raises(AssertionError):
            m.rbf.set_prior(studentT)

        # The gradients need to be checked
        assert m.checkgrad()

        # Check the singleton pattern:
        assert studentT is GPy.priors.StudentT(1, 2, 4)
        assert studentT is not GPy.priors.StudentT(2, 2, 4)

    def test_lognormal(self):
        xmin, xmax = 1, 2.5 * np.pi
        b, C, _SNR = 1, 0, 0.1
        X = np.linspace(xmin, xmax, 500)
        y = b * X + C + 1 * np.sin(X)
        y += 0.05 * np.random.randn(len(X))
        X, y = X[:, None], y[:, None]
        m = GPy.models.GPRegression(X, y)
        lognormal = GPy.priors.LogGaussian(1, 2)
        m.rbf.set_prior(lognormal)
        m.randomize()
        assert m.checkgrad()

    def test_Gamma(self):
        xmin, xmax = 1, 2.5 * np.pi
        b, C, _SNR = 1, 0, 0.1
        X = np.linspace(xmin, xmax, 500)
        y = b * X + C + 1 * np.sin(X)
        y += 0.05 * np.random.randn(len(X))
        X, y = X[:, None], y[:, None]
        m = GPy.models.GPRegression(X, y)
        Gamma = GPy.priors.Gamma(1, 1)
        m.rbf.set_prior(Gamma)
        m.randomize()
        assert m.checkgrad()

    def test_InverseGamma(self):
        # Test that this prior object can be instantiated and performs its basic functions
        # in integration.
        xmin, xmax = 1, 2.5 * np.pi
        b, C, _SNR = 1, 0, 0.1
        X = np.linspace(xmin, xmax, 500)
        y = b * X + C + 1 * np.sin(X)
        y += 0.05 * np.random.randn(len(X))
        X, y = X[:, None], y[:, None]
        m = GPy.models.GPRegression(X, y)
        InverseGamma = GPy.priors.InverseGamma(1, 1)
        m.rbf.set_prior(InverseGamma)
        m.randomize()
        assert m.checkgrad()

    def test_incompatibility(self):
        xmin, xmax = 1, 2.5 * np.pi
        b, C, _SNR = 1, 0, 0.1
        X = np.linspace(xmin, xmax, 500)
        y = b * X + C + 1 * np.sin(X)
        y += 0.05 * np.random.randn(len(X))
        X, y = X[:, None], y[:, None]
        m = GPy.models.GPRegression(X, y)
        gaussian = GPy.priors.Gaussian(1, 1)
        # setting a Gaussian prior on non-negative parameters
        # should raise an assertionerror.
        with pytest.raises(AssertionError):
            m.rbf.set_prior(gaussian)

    def test_set_prior(self):
        xmin, xmax = 1, 2.5 * np.pi
        b, C, _SNR = 1, 0, 0.1
        X = np.linspace(xmin, xmax, 500)
        y = b * X + C + 1 * np.sin(X)
        y += 0.05 * np.random.randn(len(X))
        X, y = X[:, None], y[:, None]
        m = GPy.models.GPRegression(X, y)

        gaussian = GPy.priors.Gaussian(1, 1)
        # m.rbf.set_prior(gaussian)
        # setting a Gaussian prior on non-negative parameters
        # should raise an assertionerror.
        with pytest.raises(AssertionError):
            m.rbf.set_prior(gaussian)

    def test_uniform(self):
        # The gradients here are large, and can nearly cancel in the direction that checkgrad draws. Rounding in the
        # objective then exceeds the tolerance for the default step, in about one random draw out of 17.
        np.random.seed(0)
        step = 1e-5
        xmin, xmax = 1, 2.5 * np.pi
        b, C, _SNR = 1, 0, 0.1
        X = np.linspace(xmin, xmax, 500)
        y = b * X + C + 1 * np.sin(X)
        y += 0.05 * np.random.randn(len(X))
        X, y = X[:, None], y[:, None]
        m = GPy.models.SparseGPRegression(X, y)
        uniform = GPy.priors.Uniform(0, 2)
        m.rbf.set_prior(uniform)
        m.randomize()
        assert m.checkgrad(step=step)

        m.Z.set_prior(uniform)
        m.randomize()
        assert m.checkgrad(step=step)

        m.Z.unconstrain()
        uniform = GPy.priors.Uniform(-1, 10)
        m.Z.set_prior(uniform)
        m.randomize()
        assert m.checkgrad(step=step)

        m.Z.constrain_negative()
        uniform = GPy.priors.Uniform(-1, 0)
        m.Z.set_prior(uniform)
        m.randomize()
        assert m.checkgrad(step=step)

    def test_uniform_lnpdf_support(self):
        """Uniform.lnpdf is log-density on the interval and -inf outside (#639)."""
        prior = Uniform(0.0, 1.0)
        x = np.array([-0.5, 0.0, 0.5, 1.0, 1.5])
        logp = prior.lnpdf(x)
        np.testing.assert_allclose(logp[1:4], -np.log(1.0))
        assert np.isneginf(logp[0]) and np.isneginf(logp[4])
        np.testing.assert_allclose(prior.pdf(x[1:4]), 1.0)
        assert prior.pdf(x[0]) == 0.0

    def test_set_gaussian_for_reals(self):
        xmin, xmax = 1, 2.5 * np.pi
        b, C, _SNR = 1, 0, 0.1
        X = np.linspace(xmin, xmax, 500)
        y = b * X + C + 1 * np.sin(X)
        y += 0.05 * np.random.randn(len(X))
        X, y = X[:, None], y[:, None]
        m = GPy.models.SparseGPRegression(X, y)

        gaussian = GPy.priors.Gaussian(1, 1)
        m.Z.set_prior(gaussian)
        # setting a Gaussian prior on non-negative parameters
        # should raise an assertionerror.
        # self.assertRaises(AssertionError, m.Z.set_prior, gaussian)
        assert m.checkgrad()

    def test_fixed_domain_check(self):
        xmin, xmax = 1, 2.5 * np.pi
        b, C, _SNR = 1, 0, 0.1
        X = np.linspace(xmin, xmax, 500)
        y = b * X + C + 1 * np.sin(X)
        y += 0.05 * np.random.randn(len(X))
        X, y = X[:, None], y[:, None]
        m = GPy.models.GPRegression(X, y)

        m.rbf.fix()
        gaussian = GPy.priors.Gaussian(1, 1)
        # setting a Gaussian prior on non-negative parameters
        # should raise an assertionerror.
        with pytest.raises(AssertionError):
            m.rbf.set_prior(gaussian)

    def test_fixed_domain_check1(self):
        xmin, xmax = 1, 2.5 * np.pi
        b, C, _SNR = 1, 0, 0.1
        X = np.linspace(xmin, xmax, 500)
        y = b * X + C + 1 * np.sin(X)
        y += 0.05 * np.random.randn(len(X))
        X, y = X[:, None], y[:, None]
        m = GPy.models.GPRegression(X, y)

        m.kern.lengthscale.fix()
        gaussian = GPy.priors.Gaussian(1, 1)
        # setting a Gaussian prior on non-negative parameters
        # should raise an assertionerror.
        with pytest.raises(AssertionError):
            m.rbf.set_prior(gaussian)


def initialize_gaussian_prior() -> None:
    return Gaussian(0, 1)


def initialize_uniform_prior() -> None:
    return Uniform(0, 1)


def initialize_log_gaussian_prior() -> None:
    return LogGaussian(0, 1)


def initialize_multivariate_gaussian_prior() -> None:
    return MultivariateGaussian(np.zeros(2), np.eye(2))


def initialize_gamma_prior() -> None:
    return Gamma(1, 1)


def initialize_inverse_gamma_prior() -> None:
    return InverseGamma(1, 1)


def initialize_dgplvm_prior() -> None:
    # return DGPLVM(...)
    raise NotImplementedError("No idea how to initialize this prior")


def initialize_dgplvm_kfda_prior() -> None:
    # return DGPLVM_KFDA(...)
    raise NotImplementedError("No idea how to initialize this prior")


def initialize_dgplvm_lamda_prior() -> None:
    # return DGPLVM_Lamda(...)
    raise NotImplementedError("No idea how to initialize this prior")


def initialize_dgplvm_t_prior() -> None:
    # return DGPLVM_T(1, 1, (1, 1))
    raise NotImplementedError("No idea how to initialize this prior")


def initialize_half_t_prior() -> None:
    return HalfT(1, 1)


def initialize_exponential_prior() -> None:
    return Exponential(1)


def initialize_student_t_prior() -> None:
    return StudentT(1, 1, 1)


PRIORS = {
    "Gaussian": initialize_gaussian_prior,
    "Uniform": initialize_uniform_prior,
    "LogGaussian": initialize_log_gaussian_prior,
    "MultivariateGaussian": initialize_multivariate_gaussian_prior,
    "Gamma": initialize_gamma_prior,
    "InverseGamma": initialize_inverse_gamma_prior,
    # "DGPLVM": initialize_dgplvm_prior,
    # "DGPLVM_KFDA": initialize_dgplvm_kfda_prior,
    # "DGPLVM_Lamda": initialize_dgplvm_lamda_prior,
    # "DGPLVM_T": initialize_dgplvm_t_prior,
    "HalfT": initialize_half_t_prior,
    "Exponential": initialize_exponential_prior,
    "StudentT": initialize_student_t_prior,
}


def check_prior(prior_getter: str) -> None:
    prior_getter()


def test_priors() -> None:
    for prior_name, prior_getter in PRIORS.items():
        try:
            check_prior(prior_getter)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize {prior_name} prior") from e  # noqa E501


def test_halft_matches_half_student_t() -> None:
    from scipy import integrate, stats

    prior = HalfT(2.0, 4.0)
    theta = np.array([0.3, 1.2, 2.7])
    # Twice the Student-t density with scale A and nu degrees of freedom
    np.testing.assert_allclose(prior.lnpdf(theta), np.log(2.0) + stats.t(4.0, scale=2.0).logpdf(theta))
    total, _ = integrate.quad(lambda t: np.exp(prior.lnpdf(np.array([t]))[0]), 0, np.inf)
    np.testing.assert_allclose(total, 1.0)

    eps = 1e-6
    numerical = (prior.lnpdf(theta + eps) - prior.lnpdf(theta - eps)) / (2 * eps)
    np.testing.assert_allclose(prior.lnpdf_grad(theta), numerical, rtol=1e-5)

    np.random.seed(0)
    samples = prior.rvs(40000)
    assert np.all(samples > 0)
    np.testing.assert_allclose(samples.mean(), 2.0, rtol=0.03)


def test_exponential_rvs_uses_the_rate() -> None:
    # Two Exponential priors with different rates can coexist
    assert Exponential(1.0).l == 1.0
    prior = Exponential(1.5)
    assert prior.l == 1.5
    np.random.seed(0)
    np.testing.assert_allclose(prior.rvs(40000).mean(), 1 / 1.5, rtol=0.02)


def test_set_prior_preserves_compatible_transform() -> None:
    from GPy.core.parameterization.transformations import Exponent, Logexp, NegativeExponent, NegativeLogexp

    # Positive prior preserves Exponent regardless of call order
    k1 = GPy.kern.RBF(1)
    k1.lengthscale = 2.5
    k1.lengthscale.unconstrain()
    k1.lengthscale.constrain(Exponent())
    k1.lengthscale.set_prior(Gamma(2.0, 1.0), warning=False)
    assert [c for c, _ in k1.lengthscale.constraints.items()] == [Exponent()]
    np.testing.assert_allclose(k1.lengthscale.optimizer_array, np.log([2.5]))

    k2 = GPy.kern.RBF(1)
    k2.lengthscale = 2.5
    k2.lengthscale.set_prior(Gamma(2.0, 1.0), warning=False)
    k2.lengthscale.unconstrain()
    k2.lengthscale.constrain(Exponent())
    assert [c for c, _ in k2.lengthscale.constraints.items()] == [Exponent()]
    np.testing.assert_allclose(k2.lengthscale.optimizer_array, np.log([2.5]))
    np.testing.assert_allclose(k1.log_prior(), k2.log_prior())

    # Unconstrained parameter gets Logexp when given a positive prior
    k3 = GPy.kern.RBF(1)
    k3.lengthscale.unconstrain()
    k3.lengthscale.set_prior(Gamma(2.0, 1.0), warning=False)
    assert [c for c, _ in k3.lengthscale.constraints.items()] == [Logexp()]

    # Incompatible constraint is replaced by Logexp for a positive prior
    k4 = GPy.kern.RBF(1)
    k4.lengthscale.constrain_negative(warning=False)
    k4.lengthscale.set_prior(Gamma(2.0, 1.0), warning=False)
    assert [c for c, _ in k4.lengthscale.constraints.items()] == [Logexp()]

    # Fixed element with Exponent preserves both fixed and Exponent
    k5 = GPy.kern.RBF(2, ARD=True)
    k5.lengthscale.unconstrain()
    k5.lengthscale.constrain(Exponent())
    k5.lengthscale[0:1].fix()
    k5.lengthscale.set_prior(Gamma(2.0, 1.0), warning=False)
    k5_constraints = dict(k5.lengthscale.constraints.items())
    assert Exponent() in k5_constraints
    assert k5.lengthscale.is_fixed is False
    assert np.array_equal(k5_constraints["fixed"], np.array([0]))

    # Negative prior preserves NegativeExponent, and constrains unconstrained to NegativeLogexp
    from GPy.core.parameterization.domains import _NEGATIVE

    class _DummyNegativePrior(GPy.priors.Prior):
        domain = _NEGATIVE

        def __new__(cls):
            return object.__new__(cls)

        def lnpdf(self, x):
            return -0.5 * x**2

        def lnpdf_grad(self, x):
            return -x

    neg_prior = _DummyNegativePrior()
    p_neg = GPy.core.Param("neg", np.array([-1.5]), NegativeExponent())
    p_neg.set_prior(neg_prior, warning=False)
    assert [c for c, _ in p_neg.constraints.items()] == [NegativeExponent()]

    p_unc = GPy.core.Param("neg_unc", np.array([-1.5]))
    p_unc.set_prior(neg_prior, warning=False)
    assert [c for c, _ in p_unc.constraints.items()] == [NegativeLogexp()]
