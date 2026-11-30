import warnings

import numpy as np
import pytest

import GPy
from GPy.inference.latent_function_inference import EP


def _separable_problem():
    # Reproduction from backlog bug 2026-11-30_ep-unbounded-max-iters-hang: separable probit data with a
    # large prior variance. Before the fix, EP.expectation_propagation never returned.
    N = 20
    X = np.linspace(-3, 3, N)[:, None]
    y = (X[:, 0] > 0.0).astype(float)[:, None]
    K = GPy.kern.RBF(1, variance=200.0, lengthscale=3.0).K(X)
    return N, K, y


def test_default_max_iters_is_finite():
    ep = EP()
    assert np.isfinite(ep.max_iters)
    assert isinstance(ep.max_iters, int)
    assert ep.max_iters == 200


def test_separable_problem_terminates_with_warning():
    N, K, y = _separable_problem()
    ep = EP(epsilon=1e-12, delta=1.0, parallel_updates=True, ep_mode="nested")
    with pytest.warns(UserWarning, match="did not converge within max_iters=200"):
        post_params, ga_approx, cav_params, log_Z_tilde = ep.expectation_propagation(
            np.zeros(N), K, y, GPy.likelihoods.Bernoulli(), None
        )
    assert np.isfinite(log_Z_tilde)
    assert np.all(np.isfinite(ga_approx.tau))
    assert np.all(np.isfinite(ga_approx.v))


def test_explicit_small_max_iters_warns_and_stops():
    N, K, y = _separable_problem()
    ep = EP(epsilon=1e-12, max_iters=3)
    with pytest.warns(UserWarning, match="did not converge within max_iters=3"):
        ep.expectation_propagation(np.zeros(N), K, y, GPy.likelihoods.Bernoulli(), None)


def test_converging_problem_does_not_warn():
    rng = np.random.default_rng(3)
    N = 30
    X = np.sort(rng.uniform(-3, 3, size=(N, 1)), axis=0)
    y = (np.sin(X[:, 0]) + 0.3 * rng.standard_normal(N) > 0.0).astype(float)[:, None]
    K = GPy.kern.RBF(1, variance=1.0, lengthscale=1.0).K(X)
    ep = EP()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _, ga_approx, _, log_Z_tilde = ep.expectation_propagation(np.zeros(N), K, y, GPy.likelihoods.Bernoulli(), None)
    assert not [w for w in record if "did not converge" in str(w.message)]
    assert np.isfinite(log_Z_tilde)
