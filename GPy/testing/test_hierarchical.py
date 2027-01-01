"""The Hierarchical kernel: its covariance, and the gradients of a model that uses it."""

import numpy as np
import pytest

import GPy


def _data():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.tile(np.linspace(0, 5, 10), 3), np.repeat(np.arange(3.0), 10)])
    Y = np.sin(X[:, :1]) + 0.3 * X[:, 1:] * np.cos(X[:, :1]) + 0.05 * rng.normal(size=(30, 1))
    return X, Y, rng.permutation(30)


def _kernel():
    return GPy.kern.Hierarchical([GPy.kern.RBF(1, variance=0.8), GPy.kern.Matern32(1, variance=0.3, lengthscale=0.7)])


@pytest.mark.parametrize("shuffle", [False, True])
def test_covariance(shuffle):
    X, _, order = _data()
    X = X[order] if shuffle else X
    X2 = X[::3] + [0.1, 0.0]
    k = _kernel()
    base, group = GPy.kern.RBF(1, variance=0.8), GPy.kern.Matern32(1, variance=0.3, lengthscale=0.7)

    def expected(A, B):
        return base.K(A[:, :1], B[:, :1]) + group.K(A[:, :1], B[:, :1]) * (A[:, 1:] == B[:, 1:].T)

    for _ in range(2):  # the second call must not change the values
        np.testing.assert_allclose(k.K(X), expected(X, X), rtol=1e-12)
        np.testing.assert_allclose(k.K(X, X2), expected(X, X2), rtol=1e-12)
        np.testing.assert_allclose(k.Kdiag(X), np.full(30, 1.1), rtol=1e-12)


def test_model_gradient_and_order_of_the_data():
    X, Y, order = _data()

    def model(rows):
        return GPy.models.GPRegression(X[rows], Y[rows], _kernel(), noise_var=0.1)

    np.random.seed(0)
    m, shuffled = model(np.arange(30)), model(order)
    assert m.checkgrad()
    assert shuffled.checkgrad()
    np.testing.assert_allclose(shuffled.log_likelihood(), m.log_likelihood())
    np.testing.assert_allclose(shuffled.gradient, m.gradient, rtol=1e-6)


def test_index_without_data():
    """A group can be absent from the data."""
    X, Y, _ = _data()
    rows = X[:, 1] != 1
    np.random.seed(0)
    assert GPy.models.GPRegression(X[rows], Y[rows], _kernel(), noise_var=0.1).checkgrad()
