"""After a change to the constraints, the optimiser starts from the values of the parameters."""

import numpy as np
import pytest

import GPy

CHANGES = {
    "parameter": lambda m: m.likelihood.variance.unconstrain(),
    "kernel": lambda m: m.kern.unconstrain(),
    "model": lambda m: m.unconstrain(),
    "positive": lambda m: m.kern.variance.unconstrain_positive(),
    "unfix": lambda m: m.kern.lengthscale.unfix(),
}


def _model():
    X = np.linspace(0, 5, 20)[:, None]
    noise = 0.1 * np.random.default_rng(0).normal(size=X.shape)
    m = GPy.models.GPRegression(X, np.sin(X) + noise, GPy.kern.RBF(1, variance=3.0), noise_var=0.01)
    m.kern.lengthscale.fix()
    m.optimizer_array  # noqa: B018
    return m


@pytest.mark.parametrize("change", CHANGES)
def test_optimizer_array_gives_the_same_model(change):
    m = _model()
    before = m.param_array.copy()
    CHANGES[change](m)
    m.optimizer_array = m.optimizer_array.copy()
    np.testing.assert_allclose(m.param_array, before, rtol=1e-12)


def test_optimize_after_unconstrain():
    m = _model()
    before = m.log_likelihood()
    m.likelihood.variance.unconstrain()
    m.optimize()
    assert m.log_likelihood() >= before
    assert m.likelihood.variance[0] > 0
