"""CIP-0016 Phase 4a: pure Gaussian EP moments (``gaussian_ops.moments_match_ep``).

The class ``Gaussian.moments_match_ep`` delegates to the ops function. The tests check:
the closed form against numerical quadrature of the tilted distribution, the class against
the ops, float32 input returning float64, and JAX jit and gradient parity where JAX is installed.
"""

from functools import partial

import numpy as np
import pytest

import GPy
from GPy.likelihoods import gaussian_ops
from GPy.testing._jax_support import jax_backend

CASES = [
    # (y, tau, v, variance)
    (0.3, 1.7, -0.2, 0.7),
    (-1.1, 0.4, 0.5, 3.0),
    (2.0, 5.0, 1.0, 0.05),
    (0.0, 0.08, -0.3, 40.0),
]


def _quadrature_moments(y, tau, v, variance):
    """Z, mean and variance of the tilted density, by dense trapezoid quadrature over f.

    The cavity is N(f | v/tau, 1/tau) and the likelihood is N(y | f, variance).
    """
    m_c, s_c = v / tau, 1.0 / tau
    lo = min(m_c, y) - 40.0 * max(np.sqrt(s_c), np.sqrt(variance))
    hi = max(m_c, y) + 40.0 * max(np.sqrt(s_c), np.sqrt(variance))
    f = np.linspace(lo, hi, 400001)
    cav = np.exp(-0.5 * (f - m_c) ** 2 / s_c) / np.sqrt(2.0 * np.pi * s_c)
    lik = np.exp(-0.5 * (y - f) ** 2 / variance) / np.sqrt(2.0 * np.pi * variance)
    integrand = cav * lik
    Z = np.trapezoid(integrand, f)
    mean = np.trapezoid(f * integrand, f) / Z
    var = np.trapezoid((f - mean) ** 2 * integrand, f) / Z
    return Z, mean, var


@pytest.mark.parametrize("y, tau, v, variance", CASES)
def test_moments_match_closed_form_matches_quadrature(y, tau, v, variance):
    Z, mu, s2 = gaussian_ops.moments_match_ep(y, tau, v, variance)
    Zq, muq, s2q = _quadrature_moments(y, tau, v, variance)
    np.testing.assert_allclose(float(Z), Zq, rtol=1e-7)
    np.testing.assert_allclose(float(mu), muq, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(float(s2), s2q, rtol=1e-6)


@pytest.mark.parametrize("y, tau, v, variance", CASES)
def test_class_delegates_to_ops(y, tau, v, variance):
    lik = GPy.likelihoods.Gaussian(variance=variance)
    expected = gaussian_ops.moments_match_ep(y, tau, v, np.array([variance]))
    got = lik.moments_match_ep(y, tau, v)
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_length_one_inputs_keep_shape():
    y = np.array([0.4])
    tau = np.array([1.2])
    v = np.array([-0.1])
    lik = GPy.likelihoods.Gaussian(variance=0.9)
    for out in lik.moments_match_ep(y, tau, v):
        assert np.shape(out) == (1,)


def test_float32_inputs_return_float64():
    args = [np.float32(x) for x in (0.3, 1.7, -0.2)]
    for out in gaussian_ops.moments_match_ep(*args, np.float32(0.7)):
        assert np.asarray(out).dtype == np.float64


def test_mu_derivative_wrt_v_matches_finite_differences():
    # d mu_hat / d v by central differences of the ops function
    y, tau, v, variance = 0.3, 1.7, -0.2, 0.7
    eps = 1e-6
    _, mu_p, _ = gaussian_ops.moments_match_ep(y, tau, v + eps, variance)
    _, mu_m, _ = gaussian_ops.moments_match_ep(y, tau, v - eps, variance)
    fd = (float(mu_p) - float(mu_m)) / (2 * eps)
    # analytic: sigma2_hat, since mu_hat = sigma2_hat * (y / variance + v)
    _, _, s2 = gaussian_ops.moments_match_ep(y, tau, v, variance)
    np.testing.assert_allclose(fd, float(s2), rtol=1e-6)


def test_jax_jit_matches_numpy():
    jax, jnp, jb = jax_backend()
    f = jax.jit(partial(gaussian_ops.moments_match_ep, backend=jb))
    y, tau, v, variance = 0.3, 1.7, -0.2, 0.7
    got = f(jnp.asarray([y]), jnp.asarray([tau]), jnp.asarray([v]), jnp.asarray([variance]))
    expected = gaussian_ops.moments_match_ep(np.array([y]), np.array([tau]), np.array([v]), np.array([variance]))
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-14)


def test_jax_grad_matches_finite_differences():
    jax, jnp, jb = jax_backend()

    def log_Z(v, tau, y, variance):
        Z, _, _ = gaussian_ops.moments_match_ep(y, tau, v, variance, backend=jb)
        return jnp.sum(jnp.log(Z))

    grad_v = jax.grad(log_Z, argnums=0)
    y, tau, v, variance = 0.3, 1.7, -0.2, 0.7
    v0 = jnp.asarray([v])
    tau0 = jnp.asarray([tau])
    y0 = jnp.asarray([y])
    var0 = jnp.asarray([variance])
    analytic = float(grad_v(v0, tau0, y0, var0)[0])
    eps = 1e-6
    fd = (float(log_Z(v0 + eps, tau0, y0, var0)) - float(log_Z(v0 - eps, tau0, y0, var0))) / (2 * eps)
    np.testing.assert_allclose(analytic, fd, rtol=1e-6)
