"""Regression tests for the two bugs fixed under CIP-001F and the LFM1 deprecation."""

import os
import warnings

import numpy as np
import pytest

import GPy
from GPy.util import datasets


def _slope_gradient(kern, dL_dK, X, X2):
    kern.update_gradients_full(dL_dK, X, X2)
    return np.array(kern.slope.gradient, dtype=float).copy()


def _numerical_slope_gradient(kern, dL_dK, X, X2, eps=1e-6):
    base = kern.slope.values.copy()
    grad = np.zeros_like(base)
    for i in range(base.size):
        values = []
        for sign in (+1, -1):
            shifted = base.copy()
            shifted[i] += sign * eps
            kern.slope[:] = shifted
            values.append((dL_dK * kern.K(X, X2)).sum())
        grad[i] = (values[0] - values[1]) / (2 * eps)
    kern.slope[:] = base
    return grad


@pytest.mark.parametrize("n,m", [(7, 5), (6, 6), (4, 9)])
@pytest.mark.parametrize("ard", [False, True])
@pytest.mark.parametrize("ard_slope", [False, True])
@pytest.mark.parametrize("variance", [1.0, 0.9])
def test_logistic_basis_cross_covariance_slope_gradient(n, m, ard, ard_slope, variance):
    if ard and not ard_slope:
        pytest.skip("ARD requires ARD_slope")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, 1))
    X2 = rng.standard_normal((m, 1))
    dL_dK = rng.standard_normal((n, m))
    slope = [1.4, 0.6] if ard_slope else 1.4
    kern = GPy.kern.LogisticBasisFuncKernel(
        1, centers=[-0.5, 0.8], variance=variance, slope=slope, ARD=ard, ARD_slope=ard_slope
    )
    analytic = _slope_gradient(kern, dL_dK, X, X2)
    numeric = _numerical_slope_gradient(kern, dL_dK, X, X2)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)


def test_logistic_basis_symmetric_slope_gradient_still_matches_finite_differences():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((6, 1))
    dL_dK = rng.standard_normal((6, 6))
    dL_dK = dL_dK + dL_dK.T
    kern = GPy.kern.LogisticBasisFuncKernel(1, centers=[-0.5, 0.8], variance=0.9, slope=[1.4, 0.6])
    np.testing.assert_allclose(
        _slope_gradient(kern, dL_dK, X, None),
        _numerical_slope_gradient(kern, dL_dK, X, None),
        rtol=1e-5,
        atol=1e-7,
    )


def test_drosophila_knirps_builds_x_and_y_on_current_pandas(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    data_set = "drosophila_protein"
    leng = 6
    directory = tmp_path / data_set
    directory.mkdir()
    frame = pd.DataFrame(
        {
            "t": np.arange(leng, dtype=float),
            "x": np.linspace(0, 1, leng),
            "expression1": np.arange(leng, dtype=float) + 10.0,
            "expression2": np.arange(leng, dtype=float) + 20.0,
        }
    )
    frame.to_csv(os.path.join(directory, "becker_et_al.csv"), index=False)
    monkeypatch.setattr(datasets, "data_path", str(tmp_path))
    monkeypatch.setattr(datasets, "data_available", lambda name=None: True)

    result = datasets.drosophila_knirps(data_set)

    X, Y = result["X"], result["Y"]
    assert X.shape == (2 * leng, 3)
    assert Y.shape == (2 * leng, 1)
    np.testing.assert_array_equal(X[:leng, 2], 0)
    np.testing.assert_array_equal(X[leng:, 2], 1)
    np.testing.assert_array_equal(X[:leng, 0], X[leng:, 0])
    np.testing.assert_array_equal(Y[:leng, 0], frame["expression1"].to_numpy())
    np.testing.assert_array_equal(Y[leng:, 0], frame["expression2"].to_numpy())


def test_lfm1_warns_on_construction_and_is_not_exported():
    from GPy.kern.src.lfm1 import LFM1

    assert not hasattr(GPy.kern, "LFM1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        LFM1()
    messages = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
    assert len(messages) == 1
    assert "EQ_ODE1" in messages[0]
    assert "GPy2" in messages[0]
