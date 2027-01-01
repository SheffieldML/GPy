"""The second derivative of a stationary kernel, for different rows of ``X`` with the same values."""

import numpy as np

import GPy


def test_rbf_gradients_xx_for_repeated_inputs():
    k = GPy.kern.RBF(2, variance=1.7, lengthscale=0.6)
    X = np.array([[0.1, 0.4], [1.0, -0.3], [0.1, 0.4]])
    dL_dK = np.ones((3, 3))
    full = k.gradients_XX(dL_dK, X)
    np.testing.assert_allclose(full, k.gradients_XX(dL_dK, X, X.copy()), atol=1e-12)
    np.testing.assert_allclose(full[0, 2], np.eye(2) * 1.7 / 0.6**2)


def test_joint_jacobian_covariance_for_repeated_points():
    rng = np.random.default_rng(0)
    X = np.linspace(0, 3, 10)[:, None]
    m = GPy.models.GPRegression(X, np.sin(X) + 0.1 * rng.normal(size=X.shape), noise_var=0.1)
    covariance = m.predict_jacobian(np.array([[1.3], [1.3]]), full_cov=True)[1].reshape(2, 2)
    np.testing.assert_allclose(covariance, covariance[0, 0])
