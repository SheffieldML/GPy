"""CIP-0016 Phases 1-2: pure sparse (VarDTC) ops versus the GPy model, delegation, and JAX parity.

The NumPy tests always run. JAX tests are gated on ``pytest.importorskip("jax")``;
JAX is not a package dependency.
"""

import numpy as np
import pytest

import GPy
from GPy.inference.latent_function_inference import var_dtc_ops as ops
from GPy.testing._jax_support import jax_special

MODES = ["stable", "lq"]


def _problem(seed=0, N=40, M=6, D=2):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-3, 3, (N, 1))
    Y = np.sin(X) @ rng.randn(1, D) + 0.1 * rng.randn(N, D)
    Z = np.linspace(-3, 3, M)[:, None]
    return X, Y, Z


def _gpy_model(X, Y, Z, variance, lengthscale, noise, **kw):
    k = GPy.kern.RBF(1, variance=variance, lengthscale=lengthscale)
    m = GPy.models.SparseGPRegression(X, Y, kernel=k, Z=Z.copy(), **kw)
    m.Gaussian_noise.variance = noise
    m.Z.fix()
    return m


def _kernel_arrays(X, Z, v, ell):
    k = GPy.kern.RBF(1, variance=v, lengthscale=ell)
    return k.K(Z), k.K(Z, X), k.Kdiag(X), k


def _condition(mode="stable", seed=0, v=1.3, ell=0.9, s2=0.05, grads=False, **kw):
    X, Y, Z = _problem(seed)
    Kmm, Kmn, Kd, _ = _kernel_arrays(X, Z, v, ell)
    fn = ops.condition_with_gradients if grads else ops.condition
    return (X, Y, Z), fn(Kmm, Kmn, Kd, Y, s2, sparse_linalg=mode, **kw)


@pytest.mark.parametrize("mode", MODES)
def test_numpy_ops_match_gpy_vardtc(mode):
    v, ell, s2 = 1.3, 0.9, 0.05
    (X, Y, Z), (lml, state) = _condition(mode, v=v, ell=ell, s2=s2)
    m = _gpy_model(X, Y, Z, v, ell, s2)
    np.testing.assert_allclose(lml, m.log_likelihood(), rtol=1e-9)

    Xn = np.linspace(-3, 3, 11)[:, None]
    k = GPy.kern.RBF(1, variance=v, lengthscale=ell)
    mean, var = ops.predict(state, k.K(Xn, Z), k.Kdiag(Xn))
    gm, gv = m.predict_noiseless(Xn)
    np.testing.assert_allclose(mean, gm, atol=1e-8)
    np.testing.assert_allclose(var, gv[:, 0], atol=1e-8)


def test_lq_and_stable_agree():
    _, (a, _) = _condition("stable", seed=3, v=1.0, ell=1.0, s2=0.1)
    _, (b, _) = _condition("lq", seed=3, v=1.0, ell=1.0, s2=0.1)
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_legacy_mode_not_in_ops_layer():
    with pytest.raises(NotImplementedError):
        _condition("legacy")


def test_ops_module_has_no_kernel_code():
    import inspect

    assert "GPy.kern" not in inspect.getsource(ops)


# ---- Delegation (Phase 2) ---------------------------------------------------


def _vardtc_run(model_kw, mode, use_pure_ops, mean_function=False, const_jitter=1e-8):
    X, Y, Z = _problem()
    k = GPy.kern.RBF(1, variance=1.3, lengthscale=0.9)
    mf = GPy.mappings.Linear(1, 2) if mean_function else None
    if mf is not None:
        mf.randomize()
    lik = GPy.likelihoods.Gaussian(variance=0.05)
    inf = GPy.inference.latent_function_inference.VarDTC(sparse_linalg=mode, const_jitter=const_jitter)
    inf.use_pure_ops = use_pure_ops
    post, lml, gd = inf.inference(k, X, Z.copy(), lik, Y, mean_function=mf)
    return post, lml, gd, inf


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("mean_function", [False, True])
def test_delegated_matches_legacy(mode, mean_function):
    np.random.seed(1)
    ref = _vardtc_run({}, mode, False, mean_function)
    np.random.seed(1)
    new = _vardtc_run({}, mode, True, mean_function)
    np.testing.assert_allclose(new[1], ref[1], rtol=1e-10)
    for key in ref[2]:
        np.testing.assert_allclose(np.asarray(new[2][key]), np.asarray(ref[2][key]), rtol=1e-8, atol=1e-10, err_msg=key)
    for attr in ("woodbury_vector", "woodbury_inv", "_K", "_K_chol"):
        np.testing.assert_allclose(getattr(new[0], attr), getattr(ref[0], attr), rtol=1e-8, atol=1e-10, err_msg=attr)


def test_delegation_is_used_and_can_be_disabled(monkeypatch):
    calls = []
    real = ops.condition_with_gradients

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(ops, "condition_with_gradients", spy)
    _vardtc_run({}, "stable", True)
    assert calls
    calls.clear()
    _vardtc_run({}, "stable", False)
    assert not calls


def test_singular_kmm_delegated_matches_legacy():
    # Duplicated inducing inputs and no jitter: Kmm is singular. The shared jitchol
    # policy (NUMPY backend) adds jitter in both paths, so they must agree.
    X, Y, _ = _problem()
    Z = np.zeros((4, 1))
    k = GPy.kern.RBF(1)
    lik = GPy.likelihoods.Gaussian(variance=0.05)
    out = {}
    for use in (True, False):
        inf = GPy.inference.latent_function_inference.VarDTC(const_jitter=0.0)
        inf.use_pure_ops = use
        _, lml, gd = inf.inference(k, X, Z, lik, Y)
        out[use] = (lml, gd["dL_dKmm"])
    np.testing.assert_allclose(out[True][0], out[False][0], rtol=1e-8)
    np.testing.assert_allclose(out[True][1], out[False][1], rtol=1e-6, atol=1e-8)


# ---- JAX parity (gated) -----------------------------------------------------


def _jax_backend():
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

    be = ops.Backend(jnp, jnp.linalg.cholesky, solve_tri, jnp.linalg.qr, cho_solve, chol_inverse, jax_special(jnp))
    return jax, jnp, be


def _jnp_args(jnp, X, Y, Z, v, ell):
    Kmm, Kmn, Kd, _ = _kernel_arrays(X, Z, v, ell)
    return jnp.asarray(Kmm), jnp.asarray(Kmn), jnp.asarray(Kd), jnp.asarray(Y)


@pytest.mark.parametrize("mode", MODES)
def test_jax_value_and_state_parity(mode):
    jax, jnp, be = _jax_backend()
    (X, Y, Z), (ref, rs) = _condition(mode)
    args = _jnp_args(jnp, X, Y, Z, 1.3, 0.9)
    out, js = ops.condition(*args, 0.05, sparse_linalg=mode, backend=be)
    np.testing.assert_allclose(out, ref, rtol=1e-12)
    for a, b in zip(rs, js, strict=True):
        np.testing.assert_allclose(np.asarray(b), a, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("mode", MODES)
def test_hand_gradients_match_jax_grad(mode):
    jax, jnp, be = _jax_backend()
    (X, Y, Z), (_, _, g) = _condition(mode, grads=True)
    Kmm, Kmn, Kd, Yj = _jnp_args(jnp, X, Y, Z, 1.3, 0.9)

    def f(Kmm, Kmn, Kd, s2):
        return ops.condition(Kmm, Kmn, Kd, Yj, s2, sparse_linalg=mode, backend=be)[0]

    gKmm, gKmn, gKd, gs2 = jax.grad(f, argnums=(0, 1, 2, 3))(Kmm, Kmn, Kd, 0.05)
    # dL_dm is the derivative with respect to a mean subtracted from Y, so it is -dL/dY.
    gY = jax.grad(lambda Yv: ops.condition(Kmm, Kmn, Kd, Yv, 0.05, sparse_linalg=mode, backend=be)[0])(Yj)
    np.testing.assert_allclose(g.dL_dm, -np.asarray(gY), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(g.dL_dKmm, np.asarray(gKmm), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(g.dL_dKnm, np.asarray(gKmn).T, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(g.dL_dKdiag, np.asarray(gKd), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(g.dL_dnoise, float(gs2), rtol=1e-8)


@pytest.mark.parametrize("mode", MODES)
def test_jax_grad_matches_gpy_hand_gradients_and_jit(mode):
    jax, jnp, be = _jax_backend()
    X, Y, Z = _problem()
    v, ell, s2 = 1.3, 0.9, 0.05
    m = _gpy_model(X, Y, Z, v, ell, s2)
    hand = np.array([m.kern.variance.gradient, m.kern.lengthscale.gradient, m.Gaussian_noise.variance.gradient]).ravel()
    Xj, Yj, Zj = map(jnp.asarray, (X, Y, Z))

    def rbf(A, B, var, length):
        d2 = jnp.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return var * jnp.exp(-0.5 * d2 / length**2)

    def f(theta):
        Kmm, Kmn = rbf(Zj, Zj, theta[0], theta[1]), rbf(Zj, Xj, theta[0], theta[1])
        Kd = theta[0] * jnp.ones(Xj.shape[0])
        return ops.condition(Kmm, Kmn, Kd, Yj, theta[2], sparse_linalg=mode, backend=be)[0]

    theta = jnp.array([v, ell, s2])
    g = jax.jit(jax.grad(f))(theta)
    np.testing.assert_allclose(np.asarray(g), hand, rtol=1e-9)
    np.testing.assert_allclose(jax.jit(f)(theta), m.log_likelihood(), rtol=1e-9)


def test_jax_float32_degrades_not_silently_equal():
    """Record the float32 behaviour (rule R4): looser than float64 parity."""
    jax, jnp, be = _jax_backend()
    (X, Y, Z), (ref, _) = _condition()
    f32 = [a.astype(jnp.float32) for a in _jnp_args(jnp, X, Y, Z, 1.3, 0.9)]
    out, _ = ops.condition(*f32, jnp.float32(0.05), backend=be, const_jitter=1e-4)
    assert abs(float(out) - ref) / abs(ref) < 1e-2
