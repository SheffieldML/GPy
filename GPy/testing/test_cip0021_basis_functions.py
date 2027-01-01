"""CIP-0021 Phase 5: the basis function kernels are linear kernels on their basis functions."""

import numpy as np
import pytest

import GPy
from GPy.kern.src.inner_product import InnerProduct

KERNELS = {
    "Polynomial": lambda **kw: GPy.kern.PolynomialBasisFuncKernel(1, 3, variance=0.7, **kw),
    "LinearSlope": lambda **kw: GPy.kern.LinearSlopeBasisFuncKernel(1, [-1.0, 0.0], [0.0, 1.0], variance=0.7, **kw),
    "ChangePoint": lambda **kw: GPy.kern.ChangePointBasisFuncKernel(1, [-0.3, 0.4], variance=0.7, **kw),
    "Domain": lambda **kw: GPy.kern.DomainKernel(1, -1.0, 1.0, variance=0.7, **kw),
    "Logistic": lambda **kw: GPy.kern.LogisticBasisFuncKernel(
        1, [-0.5, 0.8], variance=0.7, slope=2.0, ARD_slope=kw["ARD"], **kw
    ),
}


@pytest.fixture(params=[(name, ARD) for name in KERNELS for ARD in (False, True)], ids=lambda p: f"{p[0]}-{p[1]}")
def make_kernel(request):
    name, ARD = request.param
    return lambda **kw: KERNELS[name](ARD=ARD, **kw)


def _inputs(d=1):
    rng = np.random.default_rng(0)
    return rng.normal(size=(8, d)), rng.normal(size=(5, d)), rng


def _numerical(f, x, h=1e-6):
    grad = np.zeros(x.shape)
    for i in np.ndindex(*x.shape):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        grad[i] = (f(up) - f(down)) / (2 * h)
    return grad


@pytest.mark.parametrize("X2_given", [False, True])
def test_covariance_is_linear_in_the_basis_functions(make_kernel, X2_given):
    k = make_kernel()
    assert isinstance(k, InnerProduct)
    X, X2, _ = _inputs()
    phi = k._phi(X)
    phi2 = k._phi(X2) if X2_given else phi
    expected = (phi * k.variance.values) @ phi2.T
    np.testing.assert_allclose(k.K(X, X2 if X2_given else None), expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(k.Kdiag(X), np.diag(k.K(X)), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("part", ["full", "cross", "diag"])
@pytest.mark.parametrize("active_dims", [None, [2]])
def test_gradients_match_finite_differences(make_kernel, part, active_dims):
    k = make_kernel(active_dims=active_dims)
    X, X2, rng = _inputs(1 if active_dims is None else 4)
    # Not symmetric when X2 is None, so that both inputs must contribute.
    dL = rng.normal(size={"full": (8, 8), "cross": (8, 5), "diag": 8}[part])
    X2 = X2 if part == "cross" else None

    def value(X):
        return np.sum(dL * (k.Kdiag(X) if part == "diag" else k.K(X, X2)))

    if part == "diag":
        k.update_gradients_diag(dL, X)
        dX = k.gradients_X_diag(dL, X)
    else:
        k.update_gradients_full(dL, X, X2)
        dX = k.gradients_X(dL, X, X2)
    np.testing.assert_allclose(dX, _numerical(value, X), rtol=1e-5, atol=1e-7)

    gradient = k.gradient.copy()

    def value_at(theta):
        k[:] = theta
        return value(X)

    np.testing.assert_allclose(gradient, _numerical(value_at, k.param_array.copy()), rtol=1e-5, atol=1e-7)


def test_sparse_model(make_kernel):
    X, X2, _ = _inputs()
    m = GPy.models.SparseGPRegression(X, np.sin(X), make_kernel() + GPy.kern.RBF(1), Z=X2)
    m.likelihood.variance = 0.3
    assert m.checkgrad()


def test_a_kernel_without_the_input_derivative_still_fits():
    """``_phi`` is all that a kernel needs for full regression."""

    class Sine(GPy.kern.BasisFuncKernel):
        def _phi(self, X):
            return np.sin(X[:, 0])

    X, _, rng = _inputs()
    k = Sine(1)
    assert GPy.models.GPRegression(X, np.sin(X), k).checkgrad()
    with pytest.raises(NotImplementedError, match="_dphi_dX"):
        k.gradients_X(rng.normal(size=(8, 8)), X)
