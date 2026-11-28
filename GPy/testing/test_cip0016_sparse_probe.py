"""CIP-0016 Phase 1: pure sparse (VarDTC) ops versus the GPy model, and JAX parity.

The NumPy tests always run. JAX tests are gated on ``pytest.importorskip("jax")``;
JAX is not a package dependency.
"""

import numpy as np
import pytest

import GPy
from GPy.inference.latent_function_inference import var_dtc_ops as ops

MODES = ["stable", "lq"]


def _problem(seed=0, N=40, M=6, D=2):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-3, 3, (N, 1))
    Y = np.sin(X) @ rng.randn(1, D) + 0.1 * rng.randn(N, D)
    Z = np.linspace(-3, 3, M)[:, None]
    return X, Y, Z


def _gpy_model(X, Y, Z, variance, lengthscale, noise):
    k = GPy.kern.RBF(1, variance=variance, lengthscale=lengthscale)
    m = GPy.models.SparseGPRegression(X, Y, kernel=k, Z=Z.copy())
    m.Gaussian_noise.variance = noise
    m.Z.fix()
    return m


@pytest.mark.parametrize("mode", MODES)
def test_numpy_ops_match_gpy_vardtc(mode):
    X, Y, Z = _problem()
    v, ell, s2 = 1.3, 0.9, 0.05
    m = _gpy_model(X, Y, Z, v, ell, s2)
    lml, state = ops.condition(X, Y, Z, v, ell, s2, sparse_linalg=mode)
    np.testing.assert_allclose(lml, m.log_likelihood(), rtol=1e-9)

    Xn = np.linspace(-3, 3, 11)[:, None]
    mean, var = ops.predict(state, Xn, Z, v, ell)
    gm, gv = m.predict_noiseless(Xn)
    np.testing.assert_allclose(mean, gm, atol=1e-8)
    np.testing.assert_allclose(var, gv[:, 0], atol=1e-8)


def test_lq_and_stable_agree():
    X, Y, Z = _problem(seed=3)
    a, _ = ops.condition(X, Y, Z, 1.0, 1.0, 0.1, sparse_linalg="stable")
    b, _ = ops.condition(X, Y, Z, 1.0, 1.0, 0.1, sparse_linalg="lq")
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_legacy_mode_not_in_ops_layer():
    X, Y, Z = _problem()
    with pytest.raises(NotImplementedError):
        ops.condition(X, Y, Z, 1.0, 1.0, 0.1, sparse_linalg="legacy")


# ---- JAX parity (gated) -----------------------------------------------------


def _jax_backend():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import jax.scipy.linalg as jsl

    def solve_tri(L, B, trans=False):
        return jsl.solve_triangular(L, B, lower=True, trans=1 if trans else 0)

    return jax, jnp, ops.Backend(jnp, jnp.linalg.cholesky, solve_tri, jnp.linalg.qr)


@pytest.mark.parametrize("mode", MODES)
def test_jax_value_and_state_parity(mode):
    jax, jnp, be = _jax_backend()
    X, Y, Z = _problem()
    ref, rs = ops.condition(X, Y, Z, 1.3, 0.9, 0.05, sparse_linalg=mode)
    out, js = ops.condition(
        jnp.asarray(X), jnp.asarray(Y), jnp.asarray(Z), 1.3, 0.9, 0.05, sparse_linalg=mode, backend=be
    )
    np.testing.assert_allclose(out, ref, rtol=1e-12)
    for a, b in zip(rs, js, strict=True):
        np.testing.assert_allclose(np.asarray(b), a, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("mode", MODES)
def test_jax_grad_matches_gpy_hand_gradients_and_jit(mode):
    jax, jnp, be = _jax_backend()
    X, Y, Z = _problem()
    v, ell, s2 = 1.3, 0.9, 0.05
    m = _gpy_model(X, Y, Z, v, ell, s2)
    hand = np.array([m.kern.variance.gradient, m.kern.lengthscale.gradient, m.Gaussian_noise.variance.gradient]).ravel()

    Xj, Yj, Zj = map(jnp.asarray, (X, Y, Z))

    def f(theta):
        return ops.condition(Xj, Yj, Zj, theta[0], theta[1], theta[2], sparse_linalg=mode, backend=be)[0]

    theta = jnp.array([v, ell, s2])
    g = jax.jit(jax.grad(f))(theta)
    np.testing.assert_allclose(np.asarray(g), hand, rtol=1e-9)
    np.testing.assert_allclose(jax.jit(f)(theta), m.log_likelihood(), rtol=1e-9)


def test_jax_float32_degrades_not_silently_equal():
    """Record the float32 behaviour (rule R4): looser than float64 parity."""
    jax, jnp, be = _jax_backend()
    X, Y, Z = _problem()
    ref, _ = ops.condition(X, Y, Z, 1.3, 0.9, 0.05)
    f32 = lambda a: jnp.asarray(a, dtype=jnp.float32)
    out, _ = ops.condition(
        f32(X), f32(Y), f32(Z), jnp.float32(1.3), jnp.float32(0.9), jnp.float32(0.05), backend=be, const_jitter=1e-4
    )
    assert abs(float(out) - ref) / abs(ref) < 1e-2
