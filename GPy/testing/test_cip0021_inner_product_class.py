"""CIP-0021 Phase 3: the internal ``InnerProduct`` class and the kernels built on it."""

import tracemalloc

import numpy as np
import pytest

import GPy
from GPy.kern.src.inner_product import InnerProduct

KERNELS = {
    "Linear": lambda **kw: GPy.kern.Linear(3, variances=0.7, **kw),
    "Linear_ARD": lambda **kw: GPy.kern.Linear(3, variances=[0.5, 0.8, 1.1], ARD=True, **kw),
    "Poly": lambda **kw: GPy.kern.Poly(3, variance=1.2, scale=0.8, bias=0.5, order=3, **kw),
    "MLP": lambda **kw: GPy.kern.MLP(3, variance=1.3, weight_variance=0.7, bias_variance=0.6, **kw),
    "MLP_ARD": lambda **kw: GPy.kern.MLP(3, weight_variance=np.array([0.5, 0.8, 1.1]), ARD=True, **kw),
    "ReLU": lambda **kw: GPy.kern.ReLU(3, variance=1.3, weight_variance=0.7, bias_variance=0.6, **kw),
    "ReLU_ARD": lambda **kw: GPy.kern.ReLU(3, weight_variance=np.array([0.5, 0.8, 1.1]), ARD=True, **kw),
    "TruncLinear": lambda **kw: GPy.kern.TruncLinear(3, variances=0.7, delta=0.2, **kw),
    "TruncLinear_ARD": lambda **kw: GPy.kern.TruncLinear(
        3, variances=[0.5, 0.8, 1.1], delta=[0.1, -0.2, 0.3], ARD=True, **kw
    ),
}


@pytest.fixture(params=KERNELS)
def make_kernel(request):
    return KERNELS[request.param]


def _inputs(d=3):
    rng = np.random.default_rng(0)
    return rng.normal(size=(8, d)), rng.normal(size=(5, d)), rng


def test_the_base_class_is_internal(make_kernel):
    assert isinstance(make_kernel(), InnerProduct)
    assert not hasattr(GPy.kern, "InnerProduct")


@pytest.mark.parametrize("X2_given", [False, True])
def test_gradients_follow_dL_dK(make_kernel, X2_given):
    """A cached gradient would keep the value from the first ``dL_dK``, also if it changes in place."""
    k = make_kernel()
    X, X2, rng = _inputs()
    X2 = X2 if X2_given else None
    dL = rng.normal(size=(8, 5 if X2_given else 8))
    dLdiag = rng.normal(size=8)

    def gradients():
        k.update_gradients_full(dL, X, X2)
        full = k.gradient.copy()
        k.update_gradients_diag(dLdiag, X)
        return full, k.gradient.copy(), k.gradients_X(dL, X, X2), k.gradients_X_diag(dLdiag, X)

    before = [np.array(g) for g in gradients()]
    dL *= 2.0
    dLdiag *= 2.0
    for old, new in zip(before, gradients(), strict=True):
        np.testing.assert_allclose(new, 2.0 * old, rtol=1e-12)


def test_active_dims_match_sliced_inputs(make_kernel):
    dims = [0, 2, 3]
    k, sliced = make_kernel(), make_kernel(active_dims=dims)
    X, X2, rng = _inputs(5)
    dL = rng.normal(size=(8, 5))
    np.testing.assert_allclose(sliced.K(X, X2), k.K(X[:, dims], X2[:, dims]), rtol=1e-12)
    k.update_gradients_full(dL, X[:, dims], X2[:, dims])
    sliced.update_gradients_full(dL, X, X2)
    np.testing.assert_allclose(sliced.gradient, k.gradient, rtol=1e-12)
    dX = sliced.gradients_X(dL, X, X2)
    np.testing.assert_allclose(dX[:, dims], k.gradients_X(dL, X[:, dims], X2[:, dims]), rtol=1e-12)
    assert np.all(dX[:, [1, 4]] == 0.0)


@pytest.mark.parametrize("model", ["GPR", "sparse", "GPLVM"])
def test_model_gradients(make_kernel, model):
    X, _, rng = _inputs()
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(8, 1))
    if model == "GPR":
        m = GPy.models.GPRegression(X, Y, make_kernel())
    elif model == "sparse":
        m = GPy.models.SparseGPRegression(X, Y, make_kernel(), Z=X[:4] + 0.1)
    else:
        m = GPy.models.GPLVM(np.hstack([Y, X]), 3, X=X.copy(), kernel=make_kernel())
    m.likelihood.variance = 0.3
    assert m.checkgrad()


@pytest.mark.parametrize("X2_given", [False, True])
@pytest.mark.parametrize("name", ["TruncLinear", "TruncLinear_ARD"])
def test_truncated_linear_covariance(name, X2_given):
    k = KERNELS[name]()
    X, X2, _ = _inputs()
    U = X - k.delta.values
    V = X2 - k.delta.values if X2_given else U
    expected = np.sum(k.variances.values * np.maximum(0.0, U[:, None, :] * V[None, :, :]), axis=-1)
    np.testing.assert_allclose(k.K(X, X2 if X2_given else None), expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("ARD", [False, True])
def test_truncated_linear_delta_is_zero_by_default(ARD):
    """The covariance was nan if ``variances`` was given without ``delta``."""
    k = GPy.kern.TruncLinear(2, variances=[1.5, 0.5] if ARD else 1.5, ARD=ARD)
    assert np.all(k.delta.values == 0.0)
    np.testing.assert_allclose(k.K(np.ones((1, 2))), [[2.0 if ARD else 3.0]])


def test_truncated_linear_memory():
    """Neither the covariance nor the gradients build an (n, m, input_dim) array."""
    n, q = 100, 200
    X = np.random.default_rng(0).normal(size=(n, q))
    k = GPy.kern.TruncLinear(q, ARD=True)
    tracemalloc.start()
    try:
        k.K(X)
        k.update_gradients_full(np.ones((n, n)), X)
        k.gradients_X(np.ones((n, n)), X)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < n * n * q * 8 / 4
