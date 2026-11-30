"""CIP-0016 Phase 4b (probit): Bernoulli probit and Heaviside ops, and ``Backend.special``.

The Cody helpers in ``GPy.util.normal_cdf_ops`` are checked against SciPy and against the scalar
functions they replace. The probit and Heaviside ops are checked against finite differences,
against quadrature for the EP tilted moments, and against the class. JAX parity runs where JAX is
installed.
"""

import warnings
from functools import partial

import numpy as np
import pytest
from scipy.special import log_ndtr, ndtr

import GPy
from GPy.likelihoods import bernoulli_ops
from GPy.testing._jax_support import jax_backend
from GPy.util import normal_cdf_ops
from GPy.util import univariate_Gaussian as ug
from GPy.util.backend import NUMPY

EPS = 1e-6

# Latent grid that crosses both Cody limits (|z| = 0.6629; erf argument 5.6569) and both tails.
ZGRID = np.array(
    [-40.0, -12.0, -6.0, -5.7, -5.6, -3.0, -1.0, -0.7, -0.6629, -0.5, -0.1, -1e-9, 0.0,
     1e-9, 0.1, 0.5, 0.6628, 0.6630, 0.7, 1.0, 3.0, 5.6, 5.7, 6.0, 12.0, 40.0]
)  # fmt: skip


def _fd(fn, x):
    return (fn(x + EPS) - fn(x - EPS)) / (2 * EPS)


# ---------------------------------------------------------------- Cody helpers


def test_cody_cdf_matches_scipy_ndtr():
    np.testing.assert_allclose(normal_cdf_ops.cdf_normal(np, ZGRID), ndtr(ZGRID), rtol=1e-12, atol=1e-300)


def test_cody_log_cdf_matches_scipy_log_ndtr():
    np.testing.assert_allclose(normal_cdf_ops.log_cdf_normal(np, ZGRID), log_ndtr(ZGRID), rtol=1e-10, atol=1e-12)


def test_cody_deriv_matches_exp_log_form():
    # phi(z) / Phi(z) with the log-space form the probit latent paths use
    z = ZGRID[np.abs(ZGRID) < 30]
    expected = np.exp(-0.5 * z**2 - 0.5 * np.log(2 * np.pi) - log_ndtr(z))
    np.testing.assert_allclose(normal_cdf_ops.deriv_log_cdf_normal(np, z), expected, rtol=1e-10, atol=1e-300)


def test_cody_arrays_equal_scalar_loop():
    # One code path: the vectorised call must return exactly what the scalar wrapper returns
    for fn_arr, fn_scalar in [
        (partial(normal_cdf_ops.log_cdf_normal, np), ug.logCdfNormal),
        (partial(normal_cdf_ops.deriv_log_cdf_normal, np), ug.derivLogCdfNormal),
        (partial(normal_cdf_ops.cdf_normal, np), ug.cdfNormal),
    ]:
        arr = np.asarray(fn_arr(ZGRID))
        scal = np.array([float(fn_scalar(z)) for z in ZGRID])
        np.testing.assert_array_equal(arr, scal)


def test_cody_derivative_matches_fd_of_log_cdf():
    z = np.linspace(-8, 8, 41)
    np.testing.assert_allclose(
        normal_cdf_ops.deriv_log_cdf_normal(np, z),
        _fd(lambda q: normal_cdf_ops.log_cdf_normal(np, q), z),
        rtol=1e-6,
        atol=1e-9,
    )


def test_cody_ops_emit_no_warnings_on_extended_grid():
    z = np.concatenate([ZGRID, np.linspace(-700, 700, 201)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        normal_cdf_ops.cdf_normal(np, z)
        normal_cdf_ops.log_cdf_normal(np, z)
        normal_cdf_ops.deriv_log_cdf_normal(np, z)


# ---------------------------------------------------------------- probit, latent space


def _probit_inputs():
    f = np.concatenate([ZGRID[np.abs(ZGRID) < 12], np.array([-8.0, 8.0])])[:, None]
    y = np.where(np.arange(f.shape[0]) % 2 == 0, 1.0, 0.0)[:, None]
    return f, y


def test_probit_logpdf_closed_form():
    f, y = _probit_inputs()
    expected = log_ndtr(np.where(y == 1, f, -f))
    np.testing.assert_allclose(bernoulli_ops.logpdf_probit(f, y), expected, rtol=1e-14)


def test_probit_latent_derivatives_match_fd():
    f = np.linspace(-4, 4, 33)[:, None]
    y = np.where(np.arange(33) % 2 == 0, 1.0, 0.0)[:, None]
    np.testing.assert_allclose(
        bernoulli_ops.dlogpdf_df_probit(f, y),
        _fd(lambda q: bernoulli_ops.logpdf_probit(q, y), f),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        bernoulli_ops.d2logpdf_df2_probit(f, y),
        _fd(lambda q: bernoulli_ops.dlogpdf_df_probit(q, y), f),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        bernoulli_ops.d3logpdf_df3_probit(f, y),
        _fd(lambda q: bernoulli_ops.d2logpdf_df2_probit(q, y), f),
        rtol=1e-5,
        atol=1e-7,
    )


def test_probit_latent_logpdf_finite_in_left_tail():
    f = np.array([[-40.0], [-300.0]])
    y = np.ones_like(f)
    assert np.all(np.isfinite(bernoulli_ops.logpdf_probit(f, y)))
    assert np.all(np.isfinite(bernoulli_ops.dlogpdf_df_probit(f, y)))


# ---------------------------------------------------------------- EP moments


def _quad_tilted(sign, tau, v, mass):
    """Tilted moments by quadrature: cavity N(v/tau, 1/tau) times the likelihood ``mass(sign*f)``."""
    m, sd = v / tau, 1.0 / np.sqrt(tau)
    t = np.linspace(-12, 12, 60001)
    dt = t[1] - t[0]
    f = m + sd * t
    w = np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi) * dt
    lik = w * mass(sign * f)
    Z = lik.sum()
    mu = (lik * f).sum() / Z
    s2 = (lik * (f - mu) ** 2).sum() / Z
    return Z, mu, s2


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("tau", [0.3, 1.0, 7.0])
def test_probit_ep_moments_match_quadrature(sign, tau):
    v = np.array([-3.0, -1.0, -0.2, 0.5, 2.0])
    Z, mu, s2 = bernoulli_ops.moments_match_ep_probit(sign, tau, v)
    for i, vi in enumerate(v):
        Zq, muq, s2q = _quad_tilted(sign, tau, vi, ndtr)
        np.testing.assert_allclose(Z[i], Zq, rtol=1e-8)
        np.testing.assert_allclose(mu[i], muq, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(s2[i], s2q, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_heaviside_ep_moments_match_truncated_normal(sign):
    # The Heaviside likelihood is the indicator 1{sign*f > 0}. Against the cavity N(m, s^2),
    # the tilted law is a truncated normal, with the closed form below.
    tau = 2.0
    v = np.array([-1.5, -0.3, 0.4, 1.2])
    Z, mu, s2 = bernoulli_ops.moments_match_ep_heaviside(sign, tau, v)
    for i, vi in enumerate(v):
        m, s = vi / tau, 1.0 / np.sqrt(tau)
        # reflect f -> -f for sign = -1, so the truncation is always f > 0
        mr = sign * m
        a = mr / s
        lam = np.exp(-0.5 * a * a - 0.5 * np.log(2 * np.pi)) / ndtr(a)
        mu_r = mr + s * lam
        # Var of X ~ N(mr, s^2) given X > 0 is s^2 (1 - a lam - lam^2), with a = mr/s
        s2_r = s * s * (1.0 - a * lam - lam * lam)
        np.testing.assert_allclose(Z[i], ndtr(sign * vi / np.sqrt(tau)), rtol=1e-12)
        np.testing.assert_allclose(mu[i], sign * mu_r, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(s2[i], s2_r, rtol=1e-9, atol=1e-12)


def test_probit_ep_sigma2_stays_in_range_over_grid():
    tau = np.array([0.01, 0.3, 1.0, 7.0, 1e3])[:, None]
    v = (ZGRID * 2.0)[None, :]
    with np.errstate(all="ignore"):
        _, _, s2 = bernoulli_ops.moments_match_ep_probit(np.ones_like(v), tau, v)
    assert np.all(np.isfinite(s2))
    assert np.all(s2 > 0)
    assert np.all(s2 <= 1.0 / tau + 1e-15)


def test_probit_ep_emits_no_warnings_on_extended_grid():
    tau = np.array([0.01, 1.0, 1e3])[:, None]
    v = np.linspace(-700, 700, 57)[None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for sign in (1.0, -1.0):
            bernoulli_ops.moments_match_ep_probit(sign, tau, v)
            bernoulli_ops.moments_match_ep_heaviside(sign, tau, v)


# ---------------------------------------------------------------- variational expectations


def test_variational_expectations_derivatives_match_fd():
    gh_x, gh_w = np.polynomial.hermite.hermgauss(20)
    gh_w = gh_w / np.sqrt(np.pi)
    Y = np.array([1.0, 0.0, 1.0])
    m = np.array([0.4, -1.1, 0.0])
    v = np.array([0.5, 1.3, 0.2])

    def F(mm, vv):
        return bernoulli_ops.variational_expectations_probit(Y, mm, vv, gh_x, gh_w)[0]

    _, dF_dm, dF_dv = bernoulli_ops.variational_expectations_probit(Y, m, v, gh_x, gh_w)
    np.testing.assert_allclose(dF_dm, _fd(lambda q: F(q, v), m), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(dF_dv, _fd(lambda q: F(m, q), v), rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------- predictive mean


def test_predictive_mean_matches_ndtr():
    mu = ZGRID[:, None]
    var = (np.abs(ZGRID) + 0.1)[:, None]
    np.testing.assert_allclose(bernoulli_ops.predictive_mean_probit(mu, var), ndtr(mu / np.sqrt(1 + var)), rtol=1e-14)
    np.testing.assert_allclose(bernoulli_ops.predictive_mean_heaviside(mu, var), ndtr(mu / np.sqrt(var)), rtol=1e-14)


# ---------------------------------------------------------------- float32 and class delegation


def test_probit_float32_inputs_return_float64():
    f = np.float32([-1.0, 0.5])[:, None]
    y = np.float32([1.0, 0.0])[:, None]
    for out in (
        bernoulli_ops.logpdf_probit(f, y),
        bernoulli_ops.dlogpdf_df_probit(f, y),
        bernoulli_ops.d2logpdf_df2_probit(f, y),
        bernoulli_ops.d3logpdf_df3_probit(f, y),
        bernoulli_ops.predictive_mean_probit(f, np.abs(f)),
    ):
        assert np.asarray(out).dtype == np.float64
    tau = np.float32([0.5, 2.0])
    v = np.float32([0.3, -0.4])
    for out in bernoulli_ops.moments_match_ep_probit(np.float32(1.0), tau, v):
        assert np.asarray(out).dtype == np.float64


def test_class_probit_and_heaviside_delegate_to_ops():
    probit = GPy.likelihoods.Bernoulli()
    heav = GPy.likelihoods.Bernoulli(gp_link=GPy.likelihoods.link_functions.Heaviside())
    f, y = _probit_inputs()
    np.testing.assert_array_equal(probit.logpdf(f, y), bernoulli_ops.logpdf_probit(f, y))
    np.testing.assert_array_equal(probit.dlogpdf_df(f, y), bernoulli_ops.dlogpdf_df_probit(f, y))
    np.testing.assert_array_equal(probit.d2logpdf_df2(f, y), bernoulli_ops.d2logpdf_df2_probit(f, y))
    np.testing.assert_array_equal(probit.d3logpdf_df3(f, y), bernoulli_ops.d3logpdf_df3_probit(f, y))

    Z, mu, s2 = probit.moments_match_ep(1, 0.7, 0.3)
    Zo, mo, so = bernoulli_ops.moments_match_ep_probit(1.0, 0.7, 0.3)
    assert (Z, mu, s2) == (Zo, mo, so)
    Z, mu, s2 = heav.moments_match_ep(0, 0.7, 0.3)
    Zo, mo, so = bernoulli_ops.moments_match_ep_heaviside(-1, 0.7, 0.3)
    assert (Z, mu, s2) == (Zo, mo, so)

    mu_in = ZGRID[:, None]
    var_in = (np.abs(ZGRID) + 0.1)[:, None]
    np.testing.assert_array_equal(
        probit.predictive_mean(mu_in, var_in), bernoulli_ops.predictive_mean_probit(mu_in, var_in)
    )
    np.testing.assert_array_equal(
        heav.predictive_mean(mu_in, var_in), bernoulli_ops.predictive_mean_heaviside(mu_in, var_in)
    )


def test_numpy_backend_binds_the_special_functions():
    assert NUMPY.special.log_ndtr is not None
    np.testing.assert_array_equal(NUMPY.special.ndtr(ZGRID), ndtr(ZGRID))
    np.testing.assert_array_equal(NUMPY.special.log_cdf_normal(ZGRID), normal_cdf_ops.log_cdf_normal(np, ZGRID))


# ---------------------------------------------------------------- JAX


def test_jax_probit_ops_match_numpy():
    jax, jnp, jb = jax_backend()
    f, y = _probit_inputs()
    np.testing.assert_allclose(
        jax.jit(partial(bernoulli_ops.dlogpdf_df_probit, backend=jb))(jnp.asarray(f), jnp.asarray(y)),
        bernoulli_ops.dlogpdf_df_probit(f, y),
        rtol=1e-12,
        atol=1e-14,
    )
    tau = np.array([0.3, 1.0, 7.0])
    v = np.array([-2.0, 0.1, 1.5])
    got = jax.jit(partial(bernoulli_ops.moments_match_ep_probit, 1.0, backend=jb))(jnp.asarray(tau), jnp.asarray(v))
    for g, e in zip(got, bernoulli_ops.moments_match_ep_probit(1.0, tau, v), strict=True):
        np.testing.assert_allclose(np.asarray(g), e, rtol=1e-10, atol=1e-14)


def test_jax_grad_matches_probit_derivative():
    jax, jnp, jb = jax_backend()
    f = np.linspace(-5.0, 5.0, 21)
    y = np.where(np.arange(21) % 2 == 0, 1.0, 0.0)
    grad = jax.grad(lambda z: jnp.sum(bernoulli_ops.logpdf_probit(z, jnp.asarray(y), backend=jb)))
    np.testing.assert_allclose(
        np.asarray(grad(jnp.asarray(f))),
        bernoulli_ops.dlogpdf_df_probit(f[:, None], y[:, None]).ravel(),
        rtol=1e-9,
        atol=1e-12,
    )


def test_jax_cody_log_cdf_grad_is_finite_on_the_grid():
    jax, jnp, jb = jax_backend()
    z = jnp.asarray(ZGRID[np.abs(ZGRID) < 30])
    grad = jax.grad(lambda q: jnp.sum(jb.special.log_cdf_normal(q)))
    g = np.asarray(grad(z))
    assert np.all(np.isfinite(g))
    np.testing.assert_allclose(g, normal_cdf_ops.deriv_log_cdf_normal(np, np.asarray(z)), rtol=1e-8, atol=1e-12)
