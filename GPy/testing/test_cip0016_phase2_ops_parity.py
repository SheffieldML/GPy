"""CIP-0016 Phase 2: each ops module against NumPy values, and against JAX in float64.

Every check here compares the ops layer with itself (NumPy against JAX), or with
GPy's own kernel and likelihood gradients. JAX checks skip when JAX is absent,
so the NumPy default path is always exercised by the rest of the suite.
"""

import numpy as np
import pytest

import GPy
from GPy.inference.latent_function_inference import exact_gp_ops
from GPy.kern.src import coregionalize_ops, rbf_ops, stationary_cov_ops, stationary_ops
from GPy.likelihoods import gaussian_ops
from GPy.testing._jax_support import jax_backend
from GPy.util import sparse_linalg

RTOL = 1e-10


def _X(seed=0, N=12, Q=2):
    return np.random.RandomState(seed).uniform(-2, 2, (N, Q))


# ---- rbf_ops ----------------------------------------------------------------


@pytest.mark.parametrize("ARD", [False, True])
@pytest.mark.parametrize("two", [False, True])
def test_rbf_gram_matches_numpy(ARD, two):
    _, jnp, be = jax_backend()
    X = _X()
    X2 = _X(1, N=7) if two else None
    ell = np.array([0.7, 1.3]) if ARD else 0.9
    ref = rbf_ops.K(X, 1.4, ell, X2=X2, ARD=ARD)
    got = rbf_ops.K(
        jnp.asarray(X),
        1.4,
        jnp.asarray(ell),
        X2=None if X2 is None else jnp.asarray(X2),
        ARD=ARD,
        backend=be,
    )
    np.testing.assert_allclose(np.asarray(got), ref, rtol=RTOL, atol=1e-12)


def test_rbf_gradient_wrt_inputs_matches_gpy_and_is_finite_at_zero_distance():
    """The diagonal has r = 0, where a naive sqrt has an infinite derivative (NaN under grad)."""
    jax, jnp, be = jax_backend()
    X = _X()
    ref = GPy.kern.RBF(2, variance=1.4, lengthscale=0.9).gradients_X(np.ones((12, 12)), X)
    g = jax.grad(lambda Xv: rbf_ops.K(Xv, 1.4, 0.9, backend=be).sum())(jnp.asarray(X))
    assert np.all(np.isfinite(np.asarray(g)))
    np.testing.assert_allclose(np.asarray(g), ref, rtol=1e-8, atol=1e-10)


def test_rbf_gradient_wrt_variance_is_gram_over_variance():
    jax, jnp, be = jax_backend()
    X = _X()
    K = rbf_ops.K(X, 1.4, 0.9)
    g = jax.grad(lambda v: rbf_ops.K(jnp.asarray(X), v, 0.9, backend=be).sum())(1.4)
    np.testing.assert_allclose(float(g), K.sum() / 1.4, rtol=RTOL)


def test_rbf_kdiag_matches_numpy_and_jit():
    jax, jnp, be = jax_backend()
    got = jax.jit(lambda v: rbf_ops.kdiag(5, v, backend=be))(1.4)
    np.testing.assert_allclose(np.asarray(got), rbf_ops.kdiag(5, 1.4), rtol=RTOL)


def test_rbf_derivatives_match_jax_grad_of_k_of_r():
    jax, jnp, be = jax_backend()
    r = np.linspace(0.05, 3.0, 25)
    rj = jnp.asarray(r)
    g1 = jax.vmap(jax.grad(lambda rr: rbf_ops.k_of_r(rr, 1.2, backend=be)))(rj)
    g2 = jax.vmap(jax.grad(lambda rr: rbf_ops.dk_dr(rr, 1.2, backend=be)))(rj)
    np.testing.assert_allclose(np.asarray(g1), rbf_ops.dk_dr(r, 1.2), rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(np.asarray(g2), rbf_ops.dk2_drdr(r, 1.2), rtol=RTOL, atol=1e-12)


# ---- stationary_ops ---------------------------------------------------------


def test_scaled_dist_matches_numpy_and_is_finite_under_grad():
    jax, jnp, be = jax_backend()
    X, X2 = _X(), _X(3, N=5)
    ref = stationary_ops.scaled_dist(X, 0.8, X2=X2)
    got = stationary_ops.scaled_dist(jnp.asarray(X), jnp.asarray(0.8), X2=jnp.asarray(X2), backend=be)
    np.testing.assert_allclose(np.asarray(got), ref, rtol=RTOL)
    g = jax.grad(lambda Xv: stationary_ops.scaled_dist(Xv, 0.8, backend=be).sum())(jnp.asarray(X))
    assert np.all(np.isfinite(np.asarray(g)))


def test_gradient_helpers_match_numpy():
    _, jnp, be = jax_backend()
    rs = np.random.RandomState(4)
    X, X2 = _X(), _X(5, N=6)
    tmp = rs.randn(X.shape[0], X2.shape[0])
    args = [jnp.asarray(a) for a in (tmp, X, X2)]
    np.testing.assert_allclose(
        np.asarray(stationary_ops.lengthscale_grads_sqdiff(*args, backend=be)),
        stationary_ops.lengthscale_grads_sqdiff(tmp, X, X2),
        rtol=RTOL,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        np.asarray(stationary_ops.gradients_X_from_tmp(*args, backend=be)),
        stationary_ops.gradients_X_from_tmp(tmp, X, X2),
        rtol=RTOL,
        atol=1e-10,
    )


# ---- stationary_cov_ops -----------------------------------------------------


@pytest.mark.parametrize("name", ["K_exponential", "K_matern32", "K_matern52"])
def test_matern_family_matches_numpy_and_jit(name):
    jax, jnp, be = jax_backend()
    X, X2 = _X(), _X(6, N=5)
    fn = getattr(stationary_cov_ops, name)
    ref = fn(X, 1.2, 0.9, X2=X2)
    got = jax.jit(lambda A, B: fn(A, 1.2, 0.9, X2=B, backend=be))(jnp.asarray(X), jnp.asarray(X2))
    np.testing.assert_allclose(np.asarray(got), ref, rtol=RTOL, atol=1e-12)


@pytest.mark.parametrize(
    "kname, dname",
    [
        ("exponential_k_of_r", "exponential_dk_dr"),
        ("matern32_k_of_r", "matern32_dk_dr"),
        ("matern52_k_of_r", "matern52_dk_dr"),
    ],
)
def test_matern_dk_dr_is_derivative_of_k_of_r(kname, dname):
    jax, jnp, be = jax_backend()
    r = np.linspace(0.05, 3.0, 25)
    kf = getattr(stationary_cov_ops, kname)
    dkf = getattr(stationary_cov_ops, dname)
    g = jax.vmap(jax.grad(lambda rr: kf(rr, 1.2, backend=be)))(jnp.asarray(r))
    np.testing.assert_allclose(np.asarray(g), dkf(r, 1.2), rtol=RTOL, atol=1e-12)


# ---- coregionalize_ops ------------------------------------------------------


def test_gradient_reduce_matches_numpy_under_jit_with_float_indices():
    """GPy stores index columns as floats; the gather must still work under jit."""
    jax, jnp, be = jax_backend()
    rs = np.random.RandomState(7)
    N, M, D = 9, 7, 3
    dL = rs.randn(N, M)
    idx = rs.randint(0, D, N).astype(float)
    idx2 = rs.randint(0, D, M).astype(float)
    ref = coregionalize_ops.gradient_reduce(dL, idx, idx2, D)
    got = jax.jit(lambda a, i, j: coregionalize_ops.gradient_reduce(a, i, j, D, backend=be))(
        jnp.asarray(dL), jnp.asarray(idx), jnp.asarray(idx2)
    )
    np.testing.assert_allclose(np.asarray(got), ref, rtol=RTOL, atol=1e-12)


# ---- gaussian_ops -----------------------------------------------------------


def test_gaussian_logpdf_and_derivatives_match_jax():
    jax, jnp, be = jax_backend()
    rs = np.random.RandomState(8)
    f, y, v = rs.randn(10, 1), rs.randn(10, 1), 0.3
    fj, yj = jnp.asarray(f), jnp.asarray(y)
    np.testing.assert_allclose(
        np.asarray(gaussian_ops.logpdf_link(fj, yj, v, backend=be)),
        gaussian_ops.logpdf_link(f, y, v),
        rtol=RTOL,
    )
    # d/dlink_f matches the hand derivative
    g_link = jax.grad(lambda ff: gaussian_ops.logpdf_link(ff, yj, v, backend=be).sum())(fj)
    np.testing.assert_allclose(np.asarray(g_link), gaussian_ops.dlogpdf_dlink(f, y, v), rtol=RTOL)
    # d/dvariance (a traced parameter) matches the closed form
    g_var = jax.grad(lambda vv: gaussian_ops.logpdf_link(fj, yj, vv, backend=be).sum())(v)
    expected = np.sum((y - f) ** 2) / (2 * v**2) - f.size / (2 * v)
    np.testing.assert_allclose(float(g_var), expected, rtol=RTOL)


# ---- exact_gp_ops -----------------------------------------------------------


def _exact_problem(seed=9, N=15):
    X = _X(seed, N=N, Q=1)
    K = GPy.kern.RBF(1, variance=1.0, lengthscale=0.8).K(X)
    Y = np.random.RandomState(seed + 1).randn(N, 2)
    return X, K, Y


def test_exact_log_marginal_matches_numpy_and_jit():
    jax, jnp, be = jax_backend()
    _, K, Y = _exact_problem()
    lml, dL_dK, alpha, LW, Wi = exact_gp_ops.log_marginal_and_gradients(K, Y, 0.1)
    got = jax.jit(lambda KK, YY: exact_gp_ops.log_marginal_and_gradients(KK, YY, 0.1, backend=be))(
        jnp.asarray(K), jnp.asarray(Y)
    )
    np.testing.assert_allclose(float(got[0]), lml, rtol=RTOL)
    np.testing.assert_allclose(np.asarray(got[1]), dL_dK, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.asarray(got[2]), alpha, rtol=1e-8, atol=1e-10)


def test_exact_dL_dK_is_consistent_with_noise_gradient():
    """Noise enters as ``K + s I``, so d lml / d s must equal trace(dL_dK)."""
    jax, jnp, be = jax_backend()
    _, K, Y = _exact_problem()
    _, dL_dK, _, _, _ = exact_gp_ops.log_marginal_and_gradients(K, Y, 0.1)
    Kj, Yj = jnp.asarray(K), jnp.asarray(Y)
    g = jax.grad(lambda s: exact_gp_ops.log_marginal_and_gradients(Kj, Yj, s, backend=be)[0])(0.1)
    np.testing.assert_allclose(float(g), np.trace(dL_dK), rtol=1e-7)


def test_rbf_log_marginal_matches_numpy_under_jax():
    _, jnp, be = jax_backend()
    X, _, Y = _exact_problem(seed=11, N=14)
    ref, _ = exact_gp_ops.rbf_log_marginal(X, Y[:, :1], 1.0, 0.8, 0.1)
    got, _ = exact_gp_ops.rbf_log_marginal(jnp.asarray(X), jnp.asarray(Y[:, :1]), 1.0, 0.8, 0.1, backend=be)
    np.testing.assert_allclose(float(got), ref, rtol=1e-9)


# ---- sparse_linalg ----------------------------------------------------------


def test_lq_factor_sign_normalisation_keeps_product():
    """Regression: normalising signs must keep L @ Q = W and L L^T = W W^T.

    QR of W.T gives a mix of diagonal signs for generic W (the production
    shape W = [I F] never does, which is why this was not caught earlier).
    """
    W = np.random.RandomState(12).randn(4, 9)
    L, Q = sparse_linalg.lq_factor(W)
    assert np.all(np.diag(L) > 0)
    np.testing.assert_allclose(L @ Q, W, atol=1e-10)
    np.testing.assert_allclose(L @ L.T, W @ W.T, atol=1e-10)


def test_lq_factor_matches_numpy_under_jax():
    _, jnp, be = jax_backend()
    W = np.random.RandomState(12).randn(4, 9)
    L, Q = sparse_linalg.lq_factor(W)
    Lj, Qj = sparse_linalg.lq_factor(jnp.asarray(W), backend=be)
    np.testing.assert_allclose(np.asarray(Lj), L, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(Qj), Q, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(L @ Q, W, atol=1e-10)


def test_lq_adjoint_matches_numpy_under_jax():
    _, jnp, be = jax_backend()
    rs = np.random.RandomState(13)
    L, Q = sparse_linalg.lq_factor(rs.randn(4, 9))
    Lbar, Qbar = rs.randn(4, 4), rs.randn(4, 9)
    ref = sparse_linalg.lq_adjoint(L, Q, Lbar, Qbar)
    got = sparse_linalg.lq_adjoint(jnp.asarray(L), jnp.asarray(Q), jnp.asarray(Lbar), jnp.asarray(Qbar), backend=be)
    np.testing.assert_allclose(np.asarray(got), ref, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("mode", ["stable", "lq"])
def test_factor_I_plus_AA_matches_numpy_under_jax(mode):
    _, jnp, be = jax_backend()
    F = np.random.RandomState(14).randn(5, 8)
    L, A, Q = sparse_linalg.factor_I_plus_AA(F, mode)
    Lj, Aj, Qj = sparse_linalg.factor_I_plus_AA(jnp.asarray(F), mode, backend=be)
    np.testing.assert_allclose(np.asarray(Lj), L, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(Aj), A, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(Lj) @ np.asarray(Lj).T, np.eye(5) + F @ F.T, atol=1e-10)
    if Q is None:
        assert Qj is None
    else:
        np.testing.assert_allclose(np.asarray(Qj), Q, rtol=1e-10, atol=1e-12)


# ---- precision (rule R4) ----------------------------------------------------


def test_float32_inputs_are_computed_in_float64():
    """Rule R4: ops compute in float64 whatever the input dtype.

    The result differs from the float64 result only by the rounding of the inputs.
    """
    _, jnp, be = jax_backend()
    X = _X()
    ref = rbf_ops.K(X, 1.4, 0.9)
    got = rbf_ops.K(jnp.asarray(X, dtype=jnp.float32), 1.4, 0.9, backend=be)
    assert np.asarray(got).dtype == np.float64
    np.testing.assert_allclose(np.asarray(got), ref, rtol=1e-5, atol=1e-7)
