"""WarpedGP: new data, and the scale of its outputs."""

import pickle

import numpy as np
import pytest

import GPy
from GPy.util.warping_functions import LogFunction, TanhFunction

Xnew = np.array([[1.0], [2.5], [4.0]])


def _data(n=30, seed=0):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(0, 6, (n, 1)), axis=0)
    return X, np.exp(np.sin(X) + 0.1 * rng.normal(size=(n, 1))) * 3 + 5


def _model(X, Y, normalizer=False):
    return GPy.models.WarpedGP(X, Y, warping_function=TanhFunction(2), normalizer=normalizer)


def _sample(method, X, size, seed):
    np.random.seed(seed)
    return method(X, size=size)


@pytest.fixture(params=[False, True], ids=["plain", "normalizer"])
def normalizer(request):
    return request.param


@pytest.mark.parametrize("n", [30, 41])
def test_set_XY_equals_a_new_model(normalizer, n):
    m = _model(*_data(), normalizer)
    X, Y = _data(n, seed=1)
    given = X.copy(), Y.copy()
    new = _model(X.copy(), Y.copy(), normalizer)
    for _ in range(2):  # the second time with the same data
        m.set_XY(X, Y)
        np.testing.assert_array_equal(X, given[0])
        np.testing.assert_array_equal(Y, given[1])
        np.testing.assert_allclose(m.Y_normalized, new.Y_normalized)
        np.testing.assert_allclose(m.log_likelihood(), new.log_likelihood())
        np.testing.assert_allclose(m.gradient, new.gradient)
        np.testing.assert_allclose(m.predict(Xnew), new.predict(Xnew))
    m.warping_function.d = 1.3
    new.warping_function.d = 1.3
    np.testing.assert_allclose(m.log_likelihood(), new.log_likelihood())
    np.testing.assert_array_equal(Y, given[1])
    assert m.checkgrad()


def test_set_X_and_set_Y(normalizer):
    X, Y = _data()
    X2, Y2 = _data(seed=1)
    m = _model(X, Y, normalizer)
    m.set_Y(Y2)
    np.testing.assert_allclose(m.log_likelihood(), _model(X, Y2, normalizer).log_likelihood())
    m.set_X(X2)
    np.testing.assert_allclose(m.log_likelihood(), _model(X2, Y2, normalizer).log_likelihood())


def test_noiseless_outputs_with_a_log_warping():
    """A GP on log(Y) has lognormal predictions."""
    X, Y = _data()
    m = GPy.models.WarpedGP(X, Y, warping_function=LogFunction())
    gp = GPy.models.GPRegression(X, np.log(Y))
    mu, var = gp.predict_noiseless(Xnew)
    mean, variance = m.predict_noiseless(Xnew)
    np.testing.assert_allclose(mean, np.exp(mu + var / 2), rtol=1e-8)
    np.testing.assert_allclose(variance, np.exp(2 * mu + var) * np.expm1(var), rtol=1e-6)
    np.testing.assert_allclose(
        _sample(m.posterior_samples_f, Xnew, 3, seed=1), np.exp(_sample(gp.posterior_samples_f, Xnew, 3, seed=1))
    )

    m.predict_in_warped_space = False
    np.testing.assert_allclose(m.predict_noiseless(Xnew), (mu, var))
    np.testing.assert_allclose(
        _sample(m.posterior_samples_f, Xnew, 3, seed=1), _sample(gp.posterior_samples_f, Xnew, 3, seed=1)
    )
    with pytest.raises(NotImplementedError, match="full_cov"):
        m.predict_noiseless(Xnew, full_cov=True)


def test_samples_have_the_predicted_moments(normalizer):
    m = _model(*_data(), normalizer)
    m.likelihood.variance = 0.05
    for samples, (mean, var) in (
        (_sample(m.posterior_samples, Xnew, 40000, seed=0), m.predict(Xnew)),
        (_sample(m.posterior_samples_f, Xnew, 40000, seed=0), m.predict_noiseless(Xnew)),
    ):
        np.testing.assert_allclose(samples.mean(-1), mean, atol=5 * np.sqrt(var.max() / 40000))
        np.testing.assert_allclose(samples.var(-1), var, rtol=0.06)


def test_sampled_density_agrees_with_the_exact_one(normalizer):
    X, Y = _data()
    m = _model(X, Y, normalizer)
    np.random.seed(0)
    sampled = m.log_predictive_density_sampling(X, Y, num_samples=20000)
    np.testing.assert_allclose(sampled, m.log_predictive_density(X, Y), atol=0.02)


def test_pickle(normalizer):
    m = _model(*_data(), normalizer)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m2.predict(Xnew), m.predict(Xnew))
    m2.warping_function.d = 1.3
    assert m2.checkgrad()
