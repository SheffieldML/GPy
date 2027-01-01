"""CIP-0018 Phase 4: gradients of the integral, ``ODE_*``, split and hierarchical kernels."""

import numpy as np
import pytest

import GPy
from GPy.kern.src.splitKern import SplitKern_cross

K = GPy.kern
H = 1e-6


def _indexed(n, dims, groups, rng):
    """Inputs with an index in the last column, not sorted."""
    index = rng.permutation(np.arange(n) % groups)
    return np.column_stack([rng.uniform(0.2, 3.0, (n, dims)), index.astype(float)])


def _bins(n, dims, rng):
    """The end and the start of a bin in each dimension."""
    return np.sort(rng.uniform(0, 4, (n, dims, 2)), axis=2)[:, :, ::-1].reshape(n, -1)


def _integral(name, input_dim, lengthscale):
    return lambda: getattr(K, name)(input_dim, variances=1.3, lengthscale=np.array(lengthscale))


# The kernel, its inputs, and the number of columns that are not an index
CASES = {
    "ODE_UY": (lambda: K.ODE_UY(2, lengthscale_Y=0.7, variance_Y=1.4), lambda n, r: _indexed(n, 1, 2, r), 1),
    "ODE_UYC": (lambda: K.ODE_UYC(2, lengthscale_Y=0.7, ubias=0.6), lambda n, r: _indexed(n, 1, 2, r), 1),
    "ODE_st": (lambda: K.ODE_st(3, a=0.7, b=1.3, c=0.6), lambda n, r: _indexed(n, 2, 2, r), 2),
    "ODE_t": (lambda: K.ODE_t(2, ubias=0.6), lambda n, r: _indexed(n, 1, 2, r), 1),
    "Hierarchical": (
        lambda: K.Hierarchical([K.RBF(1, variance=0.8), K.Matern32(1, lengthscale=0.7)]),
        lambda n, r: _indexed(n, 1, 3, r),
        1,
    ),
    "SplitKern": (lambda: K.SplitKern(K.RBF(1, lengthscale=0.9), 1.1), lambda n, r: _indexed(n, 1, 2, r), 1),
    "IndependentOutputs": (
        lambda: K.IndependentOutputs([K.RBF(1, lengthscale=0.9), K.Linear(1, variances=2.0)]),
        lambda n, r: _indexed(n, 1, 2, r),
        1,
    ),
    "SplitKern_cross": (
        lambda: SplitKern_cross(K.RBF(1, lengthscale=0.9), 1.1),
        lambda n, r: r.uniform(0, 3, (n, 1)),
        1,
    ),
    "Integral": (_integral("Integral", 1, [0.8]), lambda n, r: r.uniform(0.1, 3, (n, 1)), 1),
    "Integral_Limits": (_integral("Integral_Limits", 2, [0.8]), lambda n, r: _bins(n, 1, r), 2),
    "Multidimensional_Integral_Limits": (
        _integral("Multidimensional_Integral_Limits", 4, [0.8, 1.2]),
        lambda n, r: _bins(n, 2, r),
        4,
    ),
}


def _parameters(k):
    return k.kern if isinstance(k, SplitKern_cross) else k  # its kernel is not linked


def _for_parameters(k, f):
    k = _parameters(k)
    theta = k.param_array.copy()
    gradient = np.zeros(theta.size)
    for i, step in enumerate(H * np.eye(theta.size)):
        k[:] = theta + step
        up = f()
        k[:] = theta - step
        gradient[i] = (up - f()) / (2 * H)
    k[:] = theta
    return gradient


def _for_inputs(X, dims, f):
    gradient = np.zeros(X.shape)
    for n, q in np.ndindex(X.shape[0], dims):
        step = np.zeros(X.shape)
        step[n, q] = H
        gradient[n, q] = (f(X + step) - f(X - step)) / (2 * H)
    return gradient


def _check(k, X, X2, dims, rng):
    dL, dL2, dLdiag = rng.normal(size=(len(X), len(X))), rng.normal(size=(len(X), len(X2))), rng.normal(size=len(X))
    close = {"rtol": 1e-6, "atol": 2e-7}

    def parameters(update, *args):
        _parameters(k).gradient = 17.0  # a gradient that is not set is not right
        update(*args)
        return _parameters(k).gradient.copy()

    used = [not (isinstance(k, K.ODE_t) and name in ("a", "c")) for name in _names(k)]
    for args, f in (
        ((k.update_gradients_full, dL, X), lambda: np.sum(dL * k.K(X))),
        ((k.update_gradients_full, dL2, X, X2), lambda: np.sum(dL2 * k.K(X, X2))),
        ((k.update_gradients_diag, dLdiag, X), lambda: np.sum(dLdiag * k.Kdiag(X))),
    ):
        np.testing.assert_allclose(parameters(*args)[used], _for_parameters(k, f)[used], **close)

    np.testing.assert_allclose(k.gradients_X(dL, X), _for_inputs(X, dims, lambda A: np.sum(dL * k.K(A))), **close)
    np.testing.assert_allclose(
        k.gradients_X(dL2, X, X2), _for_inputs(X, dims, lambda A: np.sum(dL2 * k.K(A, X2))), **close
    )
    np.testing.assert_allclose(
        k.gradients_X_diag(dLdiag, X), _for_inputs(X, dims, lambda A: np.sum(dLdiag * k.Kdiag(A))), **close
    )


def _names(k):
    return [p.name for p in _parameters(k).flattened_parameters for _ in range(p.size)]


@pytest.mark.parametrize("case", CASES)
def test_gradients(case):
    make, inputs, dims = CASES[case]
    rng = np.random.default_rng(0)
    _check(make(), inputs(8, rng), inputs(5, rng), dims, rng)


@pytest.mark.parametrize("case", ["ODE_UY", "ODE_t", "Hierarchical", "SplitKern", "IndependentOutputs"])
def test_gradients_if_an_index_is_absent(case):
    make, inputs, dims = CASES[case]
    rng = np.random.default_rng(1)
    X, X2 = inputs(6, rng), inputs(4, rng)
    X[:, -1] = 1
    _check(make(), X, X2, dims, rng)


@pytest.mark.parametrize("case", ["ODE_UY", "ODE_UYC", "ODE_st", "ODE_t", "Integral", "Integral_Limits"])
def test_active_dims(case):
    make, inputs, _ = CASES[case]
    rng = np.random.default_rng(0)
    X, X2 = inputs(6, rng), inputs(5, rng)
    k = make()
    wide = type(k)(k.input_dim, active_dims=np.arange(k.input_dim) + 1, name="wide")
    if "Integral" in case:
        wide = type(k)(k.input_dim, variances=1.0, active_dims=np.arange(k.input_dim) + 1)
    wide[:] = k.param_array
    dL = rng.normal(size=(6, 5))
    pad = [np.column_stack([np.full(len(x), 9.0), x]) for x in (X, X2)]
    gradient = wide.gradients_X(dL, *pad)
    np.testing.assert_allclose(gradient[:, 1:], k.gradients_X(dL, X, X2), rtol=1e-12)
    np.testing.assert_array_equal(gradient[:, 0], 0.0)


@pytest.mark.parametrize("case", [c for c in CASES if "Integral" not in c])
def test_covariances_agree(case):
    """Kdiag, K(X), K(X, X) and K(X, X2), each called twice."""
    make, inputs, _ = CASES[case]
    rng = np.random.default_rng(0)
    X, X2 = inputs(8, rng), inputs(5, rng)
    k = make()
    full = np.array(k.K(np.vstack([X, X2])))
    for _ in range(2):
        np.testing.assert_allclose(k.K(X), full[:8, :8], rtol=1e-12)
        np.testing.assert_allclose(k.K(X, X.copy()), full[:8, :8], rtol=1e-12)
        np.testing.assert_allclose(k.K(X, X2), full[:8, 8:], rtol=1e-12)
        np.testing.assert_allclose(k.Kdiag(X), np.diag(full)[:8], rtol=1e-12)


@pytest.mark.parametrize("idx_p", [0, 2])
def test_detime(idx_p):
    k = K.DEtime(K.RBF(1, lengthscale=0.9), idx_p, 1.1)
    X = np.array([[t, i] for i in (0.0, 1.0) for t in (0.3, 0.9, 1.6, 2.2)])
    rng = np.random.default_rng(0)
    dL, dLdiag = rng.normal(size=(8, 8)), rng.normal(size=8)
    close = {"rtol": 1e-6, "atol": 2e-7}
    np.testing.assert_allclose(k.gradients_X(dL, X), _for_inputs(X, 1, lambda A: np.sum(dL * k.K(A))), **close)
    np.testing.assert_allclose(
        k.gradients_X_diag(dLdiag, X), _for_inputs(X, 1, lambda A: np.sum(dLdiag * k.Kdiag(A))), **close
    )
    k.update_gradients_diag(dLdiag, X)
    np.testing.assert_allclose(k.gradient, _for_parameters(k, lambda: np.sum(dLdiag * k.Kdiag(X))), **close)


def test_hierarchical_model():
    """The likelihood does not depend on the order of the data, and its gradient is right."""
    rng = np.random.default_rng(0)
    X = np.column_stack([np.tile(np.linspace(0, 5, 10), 3), np.repeat(np.arange(3.0), 10)])
    Y = np.sin(X[:, :1]) + 0.3 * X[:, 1:] * np.cos(X[:, :1]) + 0.05 * rng.normal(size=(30, 1))

    def model(order):
        kern = K.Hierarchical([K.RBF(1, variance=0.8), K.RBF(1, variance=0.3, lengthscale=0.7)])
        return GPy.models.GPRegression(X[order], Y[order], kern, noise_var=0.1)

    np.random.seed(0)
    m, shuffled = model(np.arange(30)), model(rng.permutation(30))
    assert m.checkgrad()
    assert shuffled.checkgrad()
    np.testing.assert_allclose(shuffled.log_likelihood(), m.log_likelihood())
    np.testing.assert_allclose(shuffled.gradient, m.gradient, rtol=1e-6)


def test_integral_covariances_are_integrals():
    k = K.Integral_Limits(2, variances=1.3, lengthscale=np.array([0.8]))
    x, w = np.polynomial.legendre.leggauss(30)
    (t, s), (t2, s2) = bins = np.array([[1.5, 0.2], [2.9, 1.1]])
    u, v = (t + s) / 2 + (t - s) / 2 * x, (t2 + s2) / 2 + (t2 - s2) / 2 * x
    rbf = 1.3 * np.exp(-((u[:, None] - v) ** 2) / 0.8**2)
    np.testing.assert_allclose(k.K(bins)[0, 1], (t - s) * (t2 - s2) / 4 * w @ rbf @ w, rtol=1e-10)
    np.testing.assert_allclose(k.K(bins[:1], np.column_stack([v, v]))[0], (t - s) / 2 * w @ rbf, rtol=1e-10)


def test_lfm1_has_no_silent_gradients():
    from GPy.kern.src.lfm1 import LFM1

    with pytest.warns(FutureWarning):
        k = LFM1()
    with pytest.raises(NotImplementedError, match="EQ_ODE1"):
        k.update_gradients_full(np.ones((2, 2)), np.zeros((2, 2)))
    with pytest.raises(NotImplementedError, match="EQ_ODE1"):
        k.update_gradients_diag(np.ones(2), np.zeros((2, 2)))
