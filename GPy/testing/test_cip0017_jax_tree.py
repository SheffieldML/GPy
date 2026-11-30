"""JAX check of models' optimiser vectors, with and without ties (CIP-0017 Phase 4e).

The optimiser vector is the parameter tree's free vector. JAX differentiates the
log likelihood with respect to that vector, and the model's own gradient, which
goes through the tree, must agree. A tied member enters the likelihood through
its owner's value, so JAX sums the member and owner contributions itself.

The tests are skipped unless JAX is installed (``pytest.importorskip``).
"""

import numpy as np
import pytest

import GPy
from GPy.inference.latent_function_inference import var_dtc_ops as ops
from GPy.testing._jax_support import jax_special


def _jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jax.scipy.linalg as jsl

    def solve_tri(L, B, trans=False):
        return jsl.solve_triangular(L, B, lower=True, trans=1 if trans else 0)

    def cho_solve(L, B):
        return jsl.cho_solve((L, True), B)

    def chol_inverse(L):
        return jsl.cho_solve((L, True), jnp.eye(L.shape[0], dtype=L.dtype))

    backend = ops.Backend(jnp, jnp.linalg.cholesky, solve_tri, jnp.linalg.qr, cho_solve, chol_inverse, jax_special(jnp))
    return jax, jnp, jsl, backend


def _rbf(jnp, A, B, variance, lengthscale):
    d2 = jnp.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
    return variance * jnp.exp(-0.5 * d2 / lengthscale**2)


def _exact_lml(jax, jnp, jsl, X, Y, variance, lengthscale, noise):
    K = _rbf(jnp, X, X, variance, lengthscale) + noise * jnp.eye(X.shape[0])
    L = jnp.linalg.cholesky(K)
    alpha = jsl.cho_solve((L, True), Y)
    return -0.5 * jnp.sum(Y * alpha) - jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * X.shape[0] * jnp.log(2 * jnp.pi)


def _sparse_lml(jnp, backend, X, Y, Z, variance, lengthscale, noise):
    Kmm = _rbf(jnp, Z, Z, variance, lengthscale)
    Kmn = _rbf(jnp, Z, X, variance, lengthscale)
    Kd = variance * jnp.ones(X.shape[0])
    return ops.condition(Kmm, Kmn, Kd, Y, noise, sparse_linalg="stable", backend=backend)[0]


def _problem(seed=0, N=12):
    rs = np.random.RandomState(seed)
    X = np.sort(rs.rand(N, 1) * 2.0, axis=0)
    Y = np.sin(3.0 * X) + 0.1 * rs.randn(N, 1)
    return X, Y


def _exact_model(X, Y):
    m = GPy.models.GPRegression(X, Y)
    m.rbf.variance = 1.2
    m.rbf.lengthscale = 0.8
    m.Gaussian_noise.variance = 0.05
    return m


def _sparse_model(X, Y, Z):
    m = GPy.models.SparseGPRegression(X, Y, Z=Z)
    m.inducing_inputs.fix()
    m.rbf.variance = 1.2
    m.rbf.lengthscale = 0.8
    m.Gaussian_noise.variance = 0.05
    return m


def _assert_model_matches_jax(model, theta, jax, lml_of_theta, value_rtol=1e-9, grad_rtol=1e-8):
    """The model's objective and gradient at ``theta`` agree with JAX's log likelihood.

    The exact model's tolerances are looser: GPy's exact inference differs from
    a plain Cholesky formula by about 5e-7 absolute in the value, and by about
    2e-8 relative in the gradient. Those are GPy's numerics, not the tree. A wrong
    tie sum or a wrong transform is O(1) relative, so the looser bound still catches it.
    """
    theta = np.asarray(theta, dtype=np.float64)
    lml, grad = jax.value_and_grad(lml_of_theta)(theta)
    model.optimizer_array = theta
    np.testing.assert_allclose(float(lml), model.log_likelihood(), rtol=value_rtol)
    objective, objective_grad = model._objective_grads(theta)
    np.testing.assert_allclose(np.ravel(objective), [-float(lml)], rtol=value_rtol)
    np.testing.assert_allclose(objective_grad, -np.asarray(grad), rtol=grad_rtol, atol=1e-10)


def test_exact_untied_gradient_matches_jax():
    jax, jnp, jsl, _ = _jax()
    X, Y = _problem()
    m = _exact_model(X, Y)
    Xj, Yj = jnp.asarray(X), jnp.asarray(Y)

    def lml(theta):
        v, ell, s2 = jax.nn.softplus(theta)
        return _exact_lml(jax, jnp, jsl, Xj, Yj, v, ell, s2)

    _assert_model_matches_jax(m, [0.3, -0.2, -1.0], jax, lml, value_rtol=1e-7, grad_rtol=1e-6)


def test_exact_tied_gradient_matches_jax():
    jax, jnp, jsl, _ = _jax()
    X, Y = _problem()
    m = _exact_model(X, Y)
    m.tie_to("Gaussian_noise.variance", "rbf.variance")
    assert m.optimizer_array.size == 2
    Xj, Yj = jnp.asarray(X), jnp.asarray(Y)

    def lml(theta):
        v, ell = jax.nn.softplus(theta)
        return _exact_lml(jax, jnp, jsl, Xj, Yj, v, ell, v)

    _assert_model_matches_jax(m, [0.3, -0.2], jax, lml, value_rtol=1e-7, grad_rtol=1e-6)


def test_sparse_untied_gradient_matches_jax():
    jax, jnp, _, backend = _jax()
    X, Y = _problem()
    Z = X[::3].copy()
    m = _sparse_model(X, Y, Z)
    Xj, Yj, Zj = jnp.asarray(X), jnp.asarray(Y), jnp.asarray(Z)

    def lml(theta):
        v, ell, s2 = jax.nn.softplus(theta)
        return _sparse_lml(jnp, backend, Xj, Yj, Zj, v, ell, s2)

    _assert_model_matches_jax(m, [0.3, -0.2, -1.0], jax, lml)


def test_sparse_tied_gradient_matches_jax():
    jax, jnp, _, backend = _jax()
    X, Y = _problem()
    Z = X[::3].copy()
    m = _sparse_model(X, Y, Z)
    m.tie_to("Gaussian_noise.variance", "rbf.variance")
    assert m.optimizer_array.size == 2
    Xj, Yj, Zj = jnp.asarray(X), jnp.asarray(Y), jnp.asarray(Z)

    def lml(theta):
        v, ell = jax.nn.softplus(theta)
        return _sparse_lml(jnp, backend, Xj, Yj, Zj, v, ell, v)

    _assert_model_matches_jax(m, [0.3, -0.2], jax, lml)
