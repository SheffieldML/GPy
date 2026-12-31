"""CIP-0021 Phase 4: the ``ReLU`` kernel. The tests shared by ``InnerProduct`` kernels also cover it."""

import numpy as np
import pytest

import GPy

X = np.array([[0.3, -1.2], [1.0, 0.5], [-0.7, 0.4]])
Z = np.array([[0.2, 0.9], [-1.5, 0.1]])


def test_matches_gpc():
    """Values and gradients from ``gpc.kern.ReLU`` (GPc 0.1.2)."""
    k = GPy.kern.ReLU(2, variance=1.3, weight_variance=0.7, bias_variance=0.6)
    expected = [
        [0.256273855450067, 0.4625904230386219],
        [0.7101066996760683, 0.2462832853733347],
        [0.5320498272225525, 0.8955923859252145],
    ]
    np.testing.assert_allclose(k.K(X, Z), expected, rtol=1e-12)
    k.update_gradients_full(np.array([[0.5, -1.0], [0.25, 2.0], [-0.75, 1.5]]), X, Z)
    np.testing.assert_allclose(k.variance.gradient, 0.9846084298638502, rtol=1e-12)
    np.testing.assert_allclose(k.weight_variance.gradient, 0.6847574111318433, rtol=1e-12)
    np.testing.assert_allclose(k.bias_variance.gradient, 1.3344346183845246, rtol=1e-12)


def test_is_half_the_arc_cosine_kernel_of_order_one():
    k = GPy.kern.ReLU(2)
    A, B = np.hstack([X, np.ones((3, 1))]), np.hstack([Z, np.ones((2, 1))])
    norms = np.linalg.norm(A, axis=1)[:, None] * np.linalg.norm(B, axis=1)[None, :]
    theta = np.arccos(A @ B.T / norms)
    cho_saul = norms * (np.sin(theta) + (np.pi - theta) * np.cos(theta)) / np.pi
    np.testing.assert_allclose(k.K(X, Z), cho_saul / 2.0, rtol=1e-12)


@pytest.mark.parametrize("scale", [1.0, 1e4])
def test_diagonal(scale):
    k = GPy.kern.ReLU(2, variance=1.3, weight_variance=[0.7, 0.2], bias_variance=0.6, ARD=True)
    expected = 1.3 * (np.square(scale * X) @ [0.7, 0.2] + 0.6) / 2.0
    np.testing.assert_allclose(k.Kdiag(scale * X), expected, rtol=1e-12)
    np.testing.assert_allclose(np.diag(k.K(scale * X)), expected, rtol=1e-12)


@pytest.mark.parametrize("offset", [0.0, 1e-9, 1e-6])
def test_input_gradient_for_nearly_equal_inputs(offset):
    """The gradient of ``k(x, y)`` for ``x`` tends to ``variance * w * y / 2`` as ``x`` tends to ``y``."""
    k = GPy.kern.ReLU(2, variance=1.3, weight_variance=0.7, bias_variance=0.6)
    x = X[:1]
    np.testing.assert_allclose(k.gradients_X(np.ones((1, 1)), x, x + offset), 1.3 * 0.7 * x / 2.0, rtol=1e-5)


def test_opposite_inputs():
    """``theta`` is close to ``pi``, where the covariance tends to zero."""
    k = GPy.kern.ReLU(2, bias_variance=1e-10)
    K = k.K(X, -X)
    assert np.all(np.isfinite(K))
    np.testing.assert_allclose(np.diag(K), 0.0, atol=1e-9)


def test_model_with_uncertain_inputs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 2))
    m = GPy.models.BayesianGPLVM(
        rng.normal(size=(10, 3)), 2, X=X, X_variance=np.full((10, 2), 0.2), num_inducing=4, kernel=GPy.kern.ReLU(2)
    )
    assert m.checkgrad()
