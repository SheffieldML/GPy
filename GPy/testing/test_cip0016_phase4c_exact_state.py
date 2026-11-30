"""CIP-0016 Phase 4c: exact GP conditioned state (``condition`` and ``predict``).

``condition`` and ``predict`` are checked against ``GPRegression`` (log likelihood and latent
predictive), and the gradient returned with the state is checked against finite differences.
``log_marginal_and_gradients`` keeps its values. JAX parity runs where JAX is installed.
"""

from functools import partial

import numpy as np
import pytest

import GPy
from GPy.inference.latent_function_inference import exact_gp_ops as eg
from GPy.testing._jax_support import jax_backend
from GPy.util.backend import NUMPY


def _data(N=15, D=1, seed=3):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(-3, 3, size=(N, 1)), axis=0)
    Y = np.sin(X) + 0.1 * rng.normal(size=(N, D))
    return X, Y


def _kern_and_K(X, variance=1.3, lengthscale=0.7):
    kern = GPy.kern.RBF(1, variance=variance, lengthscale=lengthscale)
    return kern, kern.K(X)


# ---------------------------------------------------------------- against GPRegression


def test_condition_log_marginal_matches_gpregression():
    X, Y = _data()
    kern = GPy.kern.RBF(1, variance=1.3, lengthscale=0.7)
    m = GPy.models.GPRegression(X, Y, kern)
    m.Gaussian_noise.variance = 0.2
    noise = float(m.Gaussian_noise.variance.values[0])
    lml, _ = eg.condition(kern.K(X), Y, noise)
    np.testing.assert_allclose(lml, m.log_likelihood(), rtol=1e-10)


def test_predict_matches_gpregression_noiseless():
    X, Y = _data()
    Xs = np.linspace(-3.5, 3.5, 21)[:, None]
    kern = GPy.kern.RBF(1, variance=1.3, lengthscale=0.7)
    m = GPy.models.GPRegression(X, Y, kern)
    m.Gaussian_noise.variance = 0.2
    noise = float(m.Gaussian_noise.variance.values[0])
    _, state = eg.condition(kern.K(X), Y, noise)
    mean, var = eg.predict(state, kern.K(Xs, X), kern.Kdiag(Xs))
    mu_gp, var_gp = m.predict_noiseless(Xs)
    np.testing.assert_allclose(mean, mu_gp, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(var, var_gp[:, 0], rtol=1e-7, atol=1e-10)


def test_predict_variance_matches_explicit_inverse():
    X, Y = _data()
    Xs = np.linspace(-2.0, 2.0, 9)[:, None]
    kern, K = _kern_and_K(X)
    Ks = kern.K(Xs, X)
    noise = 0.15
    _, state = eg.condition(K, Y, noise)
    _, _, _, _, Wi = eg.log_marginal_and_gradients(K, Y, noise)
    _, var = eg.predict(state, Ks, kern.Kdiag(Xs))
    expected = kern.Kdiag(Xs) - np.sum((Ks @ Wi) * Ks, axis=1)
    np.testing.assert_allclose(var, expected, rtol=1e-9, atol=1e-12)


def test_predict_multi_output_shapes():
    X, Y = _data(D=3)
    Xs = np.linspace(-2.0, 2.0, 7)[:, None]
    kern, K = _kern_and_K(X)
    _, state = eg.condition(K, Y, 0.1)
    mean, var = eg.predict(state, kern.K(Xs, X), kern.Kdiag(Xs))
    assert mean.shape == (7, 3)
    assert var.shape == (7,)


# ---------------------------------------------------------------- state and the gradient path


def test_state_is_a_tuple_of_arrays():
    X, Y = _data()
    kern, K = _kern_and_K(X)
    _, state = eg.condition(K, Y, 0.1)
    assert isinstance(state, eg.ExactConditionedState)
    assert state._fields == ("L", "alpha", "log_det")
    assert state.L.shape == (15, 15) and state.alpha.shape == (15, 1)
    assert np.ndim(state.log_det) == 0


def test_condition_and_gradient_path_agree():
    X, Y = _data(D=2)
    kern, K = _kern_and_K(X)
    lml, state = eg.condition(K, Y, 0.1)
    lml_g, dL_dK, alpha, LW, Wi = eg.log_marginal_and_gradients(K, Y, 0.1)
    assert lml == lml_g
    np.testing.assert_array_equal(alpha, state.alpha)
    np.testing.assert_array_equal(LW, state.L)


def test_dL_dK_matches_symmetric_finite_differences():
    X, Y = _data()
    kern, K = _kern_and_K(X)
    lml0, dL_dK, _, _, _ = eg.log_marginal_and_gradients(K, Y, 0.1)
    rng = np.random.default_rng(0)
    E = rng.normal(size=K.shape)
    E = 0.5 * (E + E.T)
    h = 1e-6
    lp, _ = eg.condition(K + h * E, Y, 0.1)
    lm, _ = eg.condition(K - h * E, Y, 0.1)
    np.testing.assert_allclose(np.sum(dL_dK * E), (lp - lm) / (2 * h), rtol=1e-6)


def test_per_observation_noise_broadcasts():
    X, Y = _data()
    kern, K = _kern_and_K(X)
    noise = np.linspace(0.05, 0.4, X.shape[0])[:, None]
    lml, state = eg.condition(K, Y, noise)
    lml_g, _, alpha, _, _ = eg.log_marginal_and_gradients(K, Y, noise)
    assert lml == lml_g
    np.testing.assert_array_equal(alpha, state.alpha)


def test_one_dimensional_targets_are_promoted():
    X, Y = _data()
    kern, K = _kern_and_K(X)
    lml_2d, state_2d = eg.condition(K, Y, 0.1)
    lml_1d, state_1d = eg.condition(K, Y[:, 0], 0.1)
    assert lml_1d == lml_2d
    assert state_1d.alpha.shape == (15, 1)


def test_float32_inputs_return_float64():
    X, Y = _data()
    kern, K = _kern_and_K(X)
    Xs = np.linspace(-2, 2, 5)[:, None]
    lml, state = eg.condition(K.astype(np.float32), Y.astype(np.float32), np.float32(0.1))
    assert np.asarray(lml).dtype == np.float64
    assert state.L.dtype == np.float64 and state.alpha.dtype == np.float64
    mean, var = eg.predict(state, kern.K(Xs, X).astype(np.float32), kern.Kdiag(Xs).astype(np.float32))
    assert mean.dtype == np.float64 and var.dtype == np.float64


def test_numpy_backend_is_the_default():
    X, Y = _data()
    kern, K = _kern_and_K(X)
    a, _ = eg.condition(K, Y, 0.1)
    b, _ = eg.condition(K, Y, 0.1, backend=NUMPY)
    assert a == b


# ---------------------------------------------------------------- JAX parity


def test_jax_condition_and_predict_match_numpy():
    jax, jnp, jb = jax_backend()
    X, Y = _data(D=2)
    Xs = np.linspace(-2.5, 2.5, 11)[:, None]
    kern, K = _kern_and_K(X)
    Ks = kern.K(Xs, X)
    lml_np, st_np = eg.condition(K, Y, 0.1)
    m_np, v_np = eg.predict(st_np, Ks, kern.Kdiag(Xs))
    lml_j, st_j = jax.jit(partial(eg.condition, backend=jb))(jnp.asarray(K), jnp.asarray(Y), 0.1)
    m_j, v_j = jax.jit(partial(eg.predict, backend=jb))(st_j, jnp.asarray(Ks), jnp.asarray(kern.Kdiag(Xs)))
    np.testing.assert_allclose(float(lml_j), lml_np, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(st_j.L), st_np.L, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(st_j.alpha), st_np.alpha, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(m_j), m_np, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(v_j), v_np, rtol=1e-10, atol=1e-12)


def test_jax_state_is_a_pytree():
    jax, jnp, jb = jax_backend()
    X, Y = _data()
    kern, K = _kern_and_K(X)
    _, st = eg.condition(jnp.asarray(K), jnp.asarray(Y), 0.1, backend=jb)
    leaves = jax.tree_util.tree_leaves(st)
    assert len(leaves) == 3
    assert isinstance(st, eg.ExactConditionedState)


def test_jax_grad_of_lml_matches_dL_dK():
    jax, jnp, jb = jax_backend()
    X, Y = _data(D=2)
    kern, K = _kern_and_K(X)
    _, dL_dK, _, _, _ = eg.log_marginal_and_gradients(K, Y, 0.1)
    grad = jax.grad(lambda Kj: eg.condition(Kj, jnp.asarray(Y), 0.1, backend=jb)[0])(jnp.asarray(K))
    np.testing.assert_allclose(np.asarray(grad), dL_dK, rtol=1e-8, atol=1e-10)


def test_jax_grad_of_lml_wrt_noise_matches_finite_differences():
    jax, jnp, jb = jax_backend()
    X, Y = _data()
    kern, K = _kern_and_K(X)
    f = lambda s: eg.condition(jnp.asarray(K), jnp.asarray(Y), s, backend=jb)[0]  # noqa: E731
    g = float(jax.grad(f)(0.1))
    h = 1e-6
    fd = (float(f(0.1 + h)) - float(f(0.1 - h))) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=1e-6)


def test_jax_predict_is_jittable_and_differentiable():
    jax, jnp, jb = jax_backend()
    X, Y = _data()
    Xs = np.linspace(-2, 2, 6)[:, None]
    kern, K = _kern_and_K(X)
    Ks = kern.K(Xs, X)

    def pred_var_sum(Kxz):
        _, st = eg.condition(jnp.asarray(K), jnp.asarray(Y), 0.1, backend=jb)
        _, var = eg.predict(st, Kxz, jnp.asarray(kern.Kdiag(Xs)), backend=jb)
        return jnp.sum(var)

    g = np.asarray(jax.jit(jax.grad(pred_var_sum))(jnp.asarray(Ks)))
    assert np.all(np.isfinite(g))
    h = 1e-6
    E = np.zeros_like(Ks)
    E[2, 3] = 1.0
    fd = (float(pred_var_sum(jnp.asarray(Ks + h * E))) - float(pred_var_sum(jnp.asarray(Ks - h * E)))) / (2 * h)
    np.testing.assert_allclose(np.sum(g * E), fd, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("N", [5, 30])
def test_jax_lml_value_matches_numpy_across_sizes(N):
    jax, jnp, jb = jax_backend()
    X, Y = _data(N=N, seed=N)
    kern, K = _kern_and_K(X)
    lml_np, _ = eg.condition(K, Y, 0.2)
    lml_j, _ = eg.condition(jnp.asarray(K), jnp.asarray(Y), 0.2, backend=jb)
    np.testing.assert_allclose(float(lml_j), lml_np, rtol=1e-12)
