# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
"""Tests for CIP-0016 Phase 5b: explicit rng in likelihood sampling and GP.posterior_samples."""

import numpy as np
import pytest

import GPy


@pytest.mark.parametrize(
    ("lik", "gp", "Y_metadata"),
    [
        (GPy.likelihoods.Gaussian(variance=0.5), np.array([[0.1], [-0.5], [1.2]]), None),
        (GPy.likelihoods.Bernoulli(), np.array([[0.2], [-0.4], [1.0]]), None),
        (GPy.likelihoods.Poisson(), np.array([[0.1], [0.5], [1.0]]), None),
        (
            GPy.likelihoods.Binomial(),
            np.array([[0.1], [-0.2], [0.5]]),
            {"trials": np.array([5, 10, 8])},
        ),
        (GPy.likelihoods.Exponential(), np.array([[0.1], [0.5], [1.0]]), None),
        (GPy.likelihoods.Gamma(), np.array([[0.1], [0.5], [1.0]]), None),
        (GPy.likelihoods.StudentT(deg_free=4.0, sigma2=0.5), np.array([[0.1], [-0.5], [1.2]]), None),
        (GPy.likelihoods.Weibull(), np.array([[0.1], [0.5], [1.0]]), None),
        (GPy.likelihoods.LogLogistic(), np.array([[0.1], [0.5], [1.0]]), None),
        (GPy.likelihoods.SkewGaussian(), np.array([[0.1], [-0.5], [1.2]]), None),
        (GPy.likelihoods.SkewExponential(), np.array([[0.1], [-0.5], [1.2]]), None),
        (
            GPy.likelihoods.MixedNoise(
                [GPy.likelihoods.Gaussian(variance=0.2), GPy.likelihoods.Gaussian(variance=0.8)]
            ),
            np.array([[0.1, 0.2], [-0.5, 0.3], [1.2, -0.1]]),
            {"output_index": np.array([[0], [1], [0]])},
        ),
    ],
)
def test_likelihood_samples_explicit_rng_reproducible_and_isolated(lik, gp, Y_metadata):
    np.random.seed(888)
    before = np.random.get_state()[1].copy()

    s1 = lik.samples(gp, Y_metadata=Y_metadata, rng=np.random.default_rng(13))
    s2 = lik.samples(gp, Y_metadata=Y_metadata, rng=13)

    after = np.random.get_state()[1].copy()
    np.testing.assert_array_equal(before, after)
    np.testing.assert_allclose(s1, s2)


def test_likelihood_predictive_sampling_explicit_rng():
    lik = GPy.likelihoods.Poisson()
    y_test = np.array([[1.0], [2.0], [0.0]])
    mu = np.array([[0.2], [0.5], [-0.1]])
    var = np.array([[0.3], [0.4], [0.2]])

    np.random.seed(777)
    before = np.random.get_state()[1].copy()

    lpd1 = lik.log_predictive_density_sampling(y_test, mu, var, num_samples=50, rng=19)
    lpd2 = lik.log_predictive_density_sampling(y_test, mu, var, num_samples=50, rng=np.random.default_rng(19))
    q1 = lik.predictive_quantiles(mu, var, (25, 75), rng=29)
    q2 = lik.predictive_quantiles(mu, var, (25, 75), rng=np.random.default_rng(29))

    after = np.random.get_state()[1].copy()
    np.testing.assert_array_equal(before, after)
    np.testing.assert_allclose(lpd1, lpd2)
    for a, b in zip(q1, q2, strict=True):
        np.testing.assert_allclose(a, b)


def test_gp_posterior_samples_explicit_rng_reproducible_and_isolated():
    X = np.linspace(0.0, 3.0, 8)[:, None]
    Y = np.sin(X)
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))
    X_new = np.linspace(0.0, 3.0, 5)[:, None]

    np.random.seed(666)
    before = np.random.get_state()[1].copy()

    y1 = m.posterior_samples(X_new, size=4, rng=31)
    y2 = m.posterior_samples(X_new, size=4, rng=np.random.default_rng(31))

    after = np.random.get_state()[1].copy()
    np.testing.assert_array_equal(before, after)
    np.testing.assert_allclose(y1, y2)
