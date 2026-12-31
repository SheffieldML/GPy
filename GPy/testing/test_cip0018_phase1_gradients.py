"""CIP-0018 Phase 1: input and diagonal gradients of the one-dimensional kernels."""

import numpy as np
import pytest

import GPy

PERIODIC = ["PeriodicExponential", "PeriodicMatern32", "PeriodicMatern52", "AperiodicMatern32", "AperiodicMatern52"]
# The lower limit matters: it was assumed to be zero in some of the gradients for the period.
LIMITS = {"default": (0.0, 4 * np.pi), "positive": (0.5, 6.0), "negative": (-1.0, 9.0)}

KERNELS = {
    "Brownian": lambda **kw: GPy.kern.Brownian(1, variance=1.3, **kw),
    "sde_Brownian": lambda **kw: GPy.kern.sde_Brownian(1, variance=1.3, **kw),
    "WienerVelocity": lambda **kw: GPy.kern.WienerVelocity(1, variance=1.3, **kw),
    "Spline": lambda **kw: GPy.kern.Spline(1, variance=0.8, c=1.5, **kw),
}
for name in PERIODIC:
    for limits, (lower, upper) in LIMITS.items():
        KERNELS[f"{name}-{limits}"] = lambda name=name, lower=lower, upper=upper, **kw: getattr(GPy.kern, name)(
            1, variance=1.7, lengthscale=0.8, period=5.0, n_freq=4, lower=lower, upper=upper, **kw
        )


@pytest.fixture(params=KERNELS)
def make_kernel(request):
    return KERNELS[request.param]


def _inputs(d=1):
    """Both signs, with no two inputs close: ``Brownian`` has a kink where they are equal."""
    rng = np.random.default_rng(0)
    points = rng.permutation(np.concatenate([np.linspace(-3.0, -0.3, 5), np.linspace(0.4, 6.0, 8)]))
    X = rng.normal(size=(13, d))
    X[:, -1] = points
    return X[:7], X[7:], rng


def _numerical(f, x, h=1e-6):
    grad = np.zeros(x.shape)
    for i in np.ndindex(*x.shape):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        grad[i] = (f(up) - f(down)) / (2 * h)
    return grad


@pytest.mark.parametrize("part", ["full", "cross", "diag"])
@pytest.mark.parametrize("active_dims", [None, [2]])
def test_gradients_match_finite_differences(make_kernel, part, active_dims):
    k = make_kernel(active_dims=active_dims)
    X, X2, rng = _inputs(1 if active_dims is None else 3)
    # Not symmetric when X2 is None, so that both inputs must contribute.
    dL = rng.normal(size={"full": (7, 7), "cross": (7, 6), "diag": 7}[part])
    X2 = X2 if part == "cross" else None

    def value(X):
        return np.sum(dL * (k.Kdiag(X) if part == "diag" else k.K(X, X2)))

    if part == "diag":
        k.update_gradients_diag(dL, X)
        dX = k.gradients_X_diag(dL, X)
    else:
        k.update_gradients_full(dL, X, X2)
        dX = k.gradients_X(dL, X, X2)
    np.testing.assert_allclose(dX, _numerical(value, X), rtol=1e-5, atol=1e-6)

    gradient = k.gradient.copy()

    def value_at(theta):
        k[:] = theta
        return value(X)

    np.testing.assert_allclose(gradient, _numerical(value_at, np.array(k.param_array)), rtol=1e-5, atol=1e-6)


def test_diagonal_agrees_with_the_full_covariance(make_kernel):
    k = make_kernel()
    X, _, rng = _inputs()
    d = rng.normal(size=7)
    np.testing.assert_allclose(k.Kdiag(X), np.diag(k.K(X)), rtol=1e-10, atol=1e-12)
    # At the kink of Brownian, this holds for the mean of the values on either side.
    np.testing.assert_allclose(k.gradients_X_diag(d, X), k.gradients_X(np.diag(d), X), rtol=1e-8, atol=1e-10)
    k.update_gradients_diag(d, X)
    gradient = k.gradient.copy()
    k.update_gradients_full(np.diag(d), X)
    np.testing.assert_allclose(gradient, k.gradient, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("model", ["sparse", "GPLVM"])
def test_model_gradients(make_kernel, model):
    X, Z, rng = _inputs()
    Y = np.sin(X)
    if model == "sparse":
        # A kernel that is always positive definite: the limits do not cover every input.
        m = GPy.models.SparseGPRegression(X, Y, make_kernel() + GPy.kern.RBF(1), Z=Z[:4])
    else:
        m = GPy.models.GPLVM(rng.normal(size=(7, 3)), 1, X=X.copy(), kernel=make_kernel() + GPy.kern.RBF(1))
    m.likelihood.variance = 0.5
    assert np.all(np.isfinite(m.gradient))
    assert m.checkgrad()


def test_brownian_at_zero():
    """The two motions meet at zero, where the gradient is taken as zero."""
    k = GPy.kern.Brownian(1)
    X = np.array([[0.0], [1.0]])
    np.testing.assert_array_equal(k.gradients_X(np.ones((2, 2)), X)[0], [0.0])
    np.testing.assert_array_equal(k.gradients_X_diag(np.ones(2), X), [[0.0], [1.0]])
