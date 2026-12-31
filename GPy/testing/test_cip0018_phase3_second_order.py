"""CIP-0018 Phase 3: second-order input gradients, ``gradients_XX`` and ``gradients_XX_diag``.

Both hold the derivative of ``K(x, x')`` for a dimension of ``x`` and then for one of ``x'``.
"""

import numpy as np
import pytest

import GPy

K = GPy.kern
ARD = {"ARD": True, "lengthscale": [0.8, 1.7]}
W = np.array([[0.7], [-1.2]])

KERNELS = {
    "RBF": lambda: K.RBF(2, variance=1.3, **ARD),
    "Matern32": lambda: K.Matern32(2, variance=1.3, lengthscale=0.8),
    "Matern32-ARD": lambda: K.Matern32(2, variance=1.3, **ARD),
    "Matern52": lambda: K.Matern52(2, variance=1.3, **ARD),
    "sde_Matern32": lambda: K.sde_Matern32(2, variance=1.3, lengthscale=0.8),
    "RatQuad": lambda: K.RatQuad(2, variance=1.3, power=1.6, **ARD),
    "Cosine": lambda: K.Cosine(2, variance=1.3, **ARD),
    "ExpQuad": lambda: K.ExpQuad(2, variance=1.3, **ARD),
    "ExpQuadCosine": lambda: K.ExpQuadCosine(2, variance=1.3, period=1.7, ARD=True, lengthscale=[6.0, 9.0]),
    "Sinc": lambda: K.Sinc(2, variance=1.3, ARD=True, lengthscale=[2.0, 3.0]),
    "GridRBF": lambda: K.GridRBF(2, variance=1.3, lengthscale=0.8, originalDimensions=2),
    "StdPeriodic": lambda: K.StdPeriodic(
        2, variance=1.3, ARD1=True, ARD2=True, period=[2.7, 3.9], lengthscale=[0.8, 1.7]
    ),
    "MLP": lambda: K.MLP(2, variance=1.3, weight_variance=[0.8, 1.7], bias_variance=0.4, ARD=True),
    "Poly": lambda: K.Poly(2, variance=1.3, scale=0.2, bias=2.0, order=3.0),
    "Poly-1": lambda: K.Poly(2, variance=1.3, scale=0.2, bias=2.0, order=1.0),
    "Linear": lambda: K.Linear(2, variances=[0.8, 1.7], ARD=True),
    "LinearFull": lambda: K.LinearFull(2, 1, W=W, kappa=np.array([0.5, 0.9])),
    "product": lambda: K.RBF(2, **ARD) * K.MLP(2),
    "product of three": lambda: K.Matern52(2, **ARD) * K.Linear(2) * K.StdPeriodic(2, period=2.7),
    "product with a sum": lambda: (K.Matern32(2) + K.Bias(2)) * K.Linear(2),
    "different dimensions": lambda: (
        K.Matern52(1, active_dims=[1]) * K.RBF(1, active_dims=[0]) + K.Linear(1, active_dims=[1])
    ),
}
if not hasattr(K, "GridRBF"):
    from GPy.kern.src.grid_kerns import GridRBF

    KERNELS["GridRBF"] = lambda: GridRBF(2, variance=1.3, lengthscale=0.8, originalDimensions=2)


def _second_differences(k, X, X2, h=1e-4):
    Q = X.shape[1]
    d = np.zeros((X.shape[0], X2.shape[0], Q, Q))
    step = h * np.eye(Q)
    for q, q2 in np.ndindex(Q, Q):
        up, down = X + step[q], X - step[q]
        up2, down2 = X2 + step[q2], X2 - step[q2]
        d[:, :, q, q2] = (k.K(up, up2) - k.K(up, down2) - k.K(down, up2) + k.K(down, down2)) / (4 * h**2)
    return d


@pytest.fixture(params=KERNELS)
def make_kernel(request):
    return KERNELS[request.param]


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return rng.normal(size=(6, 2)), rng.normal(size=(5, 2)), rng


def test_second_gradients_match_finite_differences(make_kernel, data):
    X, X2, rng = data
    k = make_kernel()
    dL = rng.normal(size=(6, 5))
    expected = dL[:, :, None, None] * _second_differences(k, X, X2)
    np.testing.assert_allclose(k.gradients_XX(dL, X, X2), expected, rtol=1e-5, atol=3e-6)


def test_second_gradients_where_inputs_are_equal(make_kernel, data):
    X, _, rng = data
    X = np.vstack([X, X[:1]])  # one input is there twice
    k = make_kernel()
    dL = rng.normal(size=(7, 7))
    second = k.gradients_XX(dL, X)
    assert np.all(np.isfinite(second))
    # The third derivative of Matern32 jumps at zero, so the differences are less accurate there.
    expected = dL[:, :, None, None] * _second_differences(k, X, X)
    np.testing.assert_allclose(second, expected, rtol=1e-3, atol=5e-3)
    np.testing.assert_allclose(second, k.gradients_XX(dL, X, X.copy()), rtol=1e-9, atol=1e-9)

    diagonal = k.gradients_XX_diag(np.diag(dL).copy(), X)
    np.testing.assert_allclose(diagonal, second[np.arange(7), np.arange(7)], rtol=1e-9, atol=1e-9)


def test_active_dims(make_kernel, data):
    X, X2, _ = data
    k = make_kernel()
    wide = np.insert(X, 1, 9.0, axis=1), np.insert(X2, 1, 9.0, axis=1)
    if k.active_dims.tolist() != [0, 1] or isinstance(k, (K.Add, K.Prod)):
        pytest.skip("the dimensions of the parts are fixed")
    k._all_dims_active = np.array([0, 2])
    k.active_dims = np.array([0, 2])
    one = np.ones((6, 5))
    second = k.gradients_XX(one, *wide)
    assert second.shape == (6, 5, 3, 3)
    np.testing.assert_allclose(
        second[:, :, [0, 2]][:, :, :, [0, 2]], make_kernel().gradients_XX(one, X, X2), rtol=1e-12
    )
    np.testing.assert_array_equal(second[:, :, 1], 0.0)
    np.testing.assert_array_equal(second[:, :, :, 1], 0.0)


def test_predict_jacobian(make_kernel, data):
    """The mean and covariance of the derivative, against differences of the posterior."""
    X, Xnew, _ = data
    k = make_kernel()
    m = GPy.models.GPRegression(X, np.sin(X[:, :1]), k, noise_var=0.1)

    class Posterior:
        def K(self, X, X2):
            solved = m.posterior.woodbury_inv.dot(k.K(m.X, X2))
            return k.K(X, X2) - k.K(X, m.X).dot(solved)

    mean, var = m.predict_jacobian(Xnew, full_cov=True)
    apart = ~np.eye(5, dtype=bool)
    np.testing.assert_allclose(var[apart], _second_differences(Posterior(), Xnew, Xnew)[apart], rtol=1e-4, atol=1e-5)
    h = 1e-5
    for q in range(2):
        step = h * np.eye(2)[q]
        slope = (m.predict_noiseless(Xnew + step)[0] - m.predict_noiseless(Xnew - step)[0]) / (2 * h)
        np.testing.assert_allclose(mean[:, q], slope, rtol=1e-5, atol=1e-6)

    _, var_diag = m.predict_jacobian(Xnew)
    np.testing.assert_allclose(var_diag, var[np.arange(5), np.arange(5)], rtol=1e-8, atol=1e-8)
    if not isinstance(k, K.Cosine):  # which is only a covariance in one dimension
        assert np.all(np.linalg.eigvalsh(var_diag) > -1e-8)


def test_coregionalized_product(data):
    X, X2, rng = data
    X, X2 = (np.column_stack([x, rng.integers(0, 2, len(x))]) for x in (X, X2))
    k = K.Matern52(2) * K.Coregionalize(1, output_dim=2, active_dims=[2])
    second = k.gradients_XX(np.ones((6, 5)), X, X2)
    factor = k.parts[1].K(X, X2)[:, :, None, None]
    expected = factor * k.parts[0].gradients_XX(np.ones((6, 5)), X, X2)
    np.testing.assert_allclose(second, expected, rtol=1e-12)
    np.testing.assert_array_equal(second[..., 2], 0.0)
    assert k.gradients_XX_diag(np.ones(6), X).shape == (6, 3, 3)


@pytest.mark.parametrize("name", ["Exponential", "OU"])
def test_rough_kernels(name, data):
    """These have second derivatives only for inputs that differ."""
    X, X2, rng = data
    k = getattr(K, name)(2, variance=1.3, **ARD)
    dL = rng.normal(size=(6, 5))
    expected = dL[:, :, None, None] * _second_differences(k, X, X2)
    np.testing.assert_allclose(k.gradients_XX(dL, X, X2), expected, rtol=1e-5, atol=3e-6)
    with pytest.raises(NotImplementedError, match="inputs are equal"):
        k.gradients_XX(np.ones((6, 6)), X)
    with pytest.raises(NotImplementedError, match="inputs are equal"):
        k.gradients_XX_diag(np.ones(6), X)


def test_sinc_second_derivative_is_accurate_near_zero():
    """The series and the exact expression agree where they meet."""
    k = K.Sinc(1)
    r = 0.1 / (2 * np.pi) * np.array([1 - 1e-9, 1 + 1e-9])
    below, above = k.dK2_drdr(r)
    np.testing.assert_allclose(below, above, rtol=1e-9)
    np.testing.assert_allclose(k.dK2_drdr_diag(), -4.0 * np.pi**2 / 3.0, rtol=1e-14)
