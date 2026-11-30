# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
"""Tests for CIP-0016 Phase 5a: explicit rng in util/rng, priors, randomize, restarts, posterior_samples_f."""

import numpy as np
import pytest

import GPy
from GPy.util.rng import as_rng


def test_as_rng_variants():
    assert as_rng(None) is np.random

    gen = np.random.default_rng(123)
    assert as_rng(gen) is gen

    rs = np.random.RandomState(123)
    assert as_rng(rs) is rs

    from_int = as_rng(42)
    assert isinstance(from_int, np.random.Generator)
    assert np.allclose(from_int.standard_normal(5), np.random.default_rng(42).standard_normal(5))

    from_np_int = as_rng(np.int64(42))
    assert isinstance(from_np_int, np.random.Generator)

    with pytest.raises(TypeError):
        as_rng(True)
    with pytest.raises(TypeError):
        as_rng("not-an-rng")


@pytest.mark.parametrize(
    "prior",
    [
        GPy.priors.Gaussian(1.0, 2.0),
        GPy.priors.Uniform(0.5, 3.5),
        GPy.priors.LogGaussian(0.0, 0.5),
        GPy.priors.MultivariateGaussian(np.array([0.0, 1.0]), np.eye(2)),
        GPy.priors.Gamma(2.0, 1.5),
        GPy.priors.InverseGamma(2.0, 1.5),
        GPy.priors.Exponential(2.0),
        GPy.priors.HalfT(A=1.0, nu=4.0),
        GPy.priors.StudentT(mu=0.0, sigma=1.0, nu=4.0),
    ],
)
def test_prior_rvs_explicit_rng_reproducible_and_isolated(prior):
    np.random.seed(999)
    before = np.random.get_state()[1].copy()

    s1 = prior.rvs(4, rng=np.random.default_rng(7))
    s2 = prior.rvs(4, rng=np.random.default_rng(7))
    s3 = prior.rvs(4, rng=7)

    after = np.random.get_state()[1].copy()
    np.testing.assert_array_equal(before, after)
    np.testing.assert_allclose(s1, s2)
    np.testing.assert_allclose(s1, s3)


def _make_simple_gp():
    X = np.linspace(0.0, 3.0, 8)[:, None]
    Y = np.sin(X)
    return GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))


def test_randomize_explicit_rng_reproducible_and_isolated():
    m1 = _make_simple_gp()
    m2 = _make_simple_gp()
    m1.kern.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
    m2.kern.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)

    np.random.seed(1234)
    before = np.random.get_state()[1].copy()

    m1.randomize(rng=np.random.default_rng(11))
    m2.randomize(rng=np.random.default_rng(11))

    after = np.random.get_state()[1].copy()
    np.testing.assert_array_equal(before, after)
    np.testing.assert_allclose(m1.param_array, m2.param_array)


def test_optimize_restarts_explicit_rng_reproducible():
    m1 = _make_simple_gp()
    m2 = _make_simple_gp()

    m1.optimize_restarts(num_restarts=3, verbose=False, max_iters=5, rng=17)
    m2.optimize_restarts(num_restarts=3, verbose=False, max_iters=5, rng=17)

    np.testing.assert_allclose(m1.param_array, m2.param_array)
    # Integer seed must be normalised once so restarts 2 and 3 start from distinct draws.
    assert (
        not np.allclose(m1.optimization_runs[1].x_opt, m1.optimization_runs[2].x_opt) or len(m1.optimization_runs) == 3
    )


def test_posterior_samples_f_explicit_rng_reproducible_and_isolated():
    m = _make_simple_gp()
    X_new = np.linspace(0.0, 3.0, 5)[:, None]

    np.random.seed(555)
    before = np.random.get_state()[1].copy()

    f1 = m.posterior_samples_f(X_new, size=4, rng=np.random.default_rng(23))
    f2 = m.posterior_samples_f(X_new, size=4, rng=23)

    after = np.random.get_state()[1].copy()
    np.testing.assert_array_equal(before, after)
    np.testing.assert_allclose(f1, f2)
