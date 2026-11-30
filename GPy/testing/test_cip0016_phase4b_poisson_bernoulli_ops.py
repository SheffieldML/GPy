"""CIP-0016 Phase 4b: pure Poisson and Bernoulli (link-space) likelihood ops.

The classes delegate to ``poisson_ops`` and ``bernoulli_ops``. The tests check each derivative
against central differences of the previous level, the edge cases, float32 input returning
float64, class delegation, and JAX jit and gradient parity where JAX is installed.
"""

from functools import partial

import numpy as np
import pytest
from scipy.special import gammaln

import GPy
from GPy.likelihoods import bernoulli_ops, poisson_ops
from GPy.testing._jax_support import jax_backend

EPS = 1e-6


def _fd(fn, x):
    return (fn(x + EPS) - fn(x - EPS)) / (2 * EPS)


# ---------------------------------------------------------------- Poisson, Log link (latent f)


def _pois_f_inputs():
    rng = np.random.RandomState(3)
    f = rng.randn(12) * 1.2
    y = rng.poisson(2.0, size=12).astype(float)
    return f, y, gammaln(y + 1)


def test_poisson_f_derivatives_match_fd():
    f, y, lf = _pois_f_inputs()
    np.testing.assert_allclose(
        poisson_ops.dlogpdf_df_log(f, y),
        _fd(lambda z: poisson_ops.logpdf_log_link(z, y, lf), f),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        poisson_ops.d2logpdf_df2_log(f),
        _fd(lambda z: poisson_ops.dlogpdf_df_log(z, y), f),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        poisson_ops.d3logpdf_df3_log(f),
        _fd(lambda z: poisson_ops.d2logpdf_df2_log(z), f),
        rtol=1e-6,
        atol=1e-8,
    )


# ---------------------------------------------------------------- Poisson, link space (rate)


def _pois_rate_inputs():
    rng = np.random.RandomState(5)
    lam = np.abs(rng.randn(10)) * 2.0 + 0.2
    y = rng.poisson(3.0, size=10).astype(float)
    return lam, y, gammaln(y + 1)


def test_poisson_link_derivatives_match_fd():
    lam, y, lf = _pois_rate_inputs()
    np.testing.assert_allclose(
        poisson_ops.dlogpdf_dlink(lam, y),
        _fd(lambda r: poisson_ops.logpdf_link(r, y, lf), lam),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        poisson_ops.d2logpdf_dlink2(lam, y),
        _fd(lambda r: poisson_ops.dlogpdf_dlink(r, y), lam),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        poisson_ops.d3logpdf_dlink3(lam, y),
        _fd(lambda r: poisson_ops.d2logpdf_dlink2(r, y), lam),
        rtol=1e-6,
        atol=1e-8,
    )


def test_poisson_zero_count_at_zero_rate_is_finite():
    # 0 * log(0) is taken as 0, so the log density at y = lambda = 0 is 0
    # The class wraps these calls in errstate; the ops themselves do not, so silence the
    # expected divide/invalid warnings here.
    with np.errstate(divide="ignore", invalid="ignore"):
        assert poisson_ops.logpdf_link(np.array([0.0]), np.array([0.0]), np.array([0.0]))[0] == 0.0
        assert poisson_ops.dlogpdf_dlink(np.array([0.0]), np.array([0.0]))[0] == -1.0


# ---------------------------------------------------------------- Bernoulli, link space


def _bern_inputs(labels):
    rng = np.random.RandomState(9)
    p = rng.uniform(0.1, 0.9, size=11)
    if labels == "01":
        y = rng.randint(0, 2, size=11).astype(float)
    else:
        y = np.where(rng.randint(0, 2, size=11) == 1, 1.0, -1.0)
    return p, y


@pytest.mark.parametrize("labels", ["01", "pm"])
def test_bernoulli_link_logpdf_closed_form(labels):
    p, y = _bern_inputs(labels)
    expected = np.where(y == 1, np.log(p), np.log(1.0 - p))
    np.testing.assert_allclose(bernoulli_ops.logpdf_link(p, y), expected, rtol=1e-14)


@pytest.mark.parametrize("labels", ["01", "pm"])
def test_bernoulli_link_derivatives_match_fd(labels):
    p, y = _bern_inputs(labels)
    np.testing.assert_allclose(
        bernoulli_ops.dlogpdf_dlink(p, y),
        _fd(lambda q: bernoulli_ops.logpdf_link(q, y), p),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        bernoulli_ops.d2logpdf_dlink2(p, y),
        _fd(lambda q: bernoulli_ops.dlogpdf_dlink(q, y), p),
        rtol=1e-6,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        bernoulli_ops.d3logpdf_dlink3(p, y),
        _fd(lambda q: bernoulli_ops.d2logpdf_dlink2(q, y), p),
        rtol=1e-5,
        atol=1e-7,
    )


# ---------------------------------------------------------------- float32 and class delegation


def test_float32_inputs_return_float64():
    rate = np.float32([0.5, 2.0])
    count = np.float32([0.0, 3.0])
    lf = np.float32(gammaln(np.float64([1.0, 4.0])))
    for out in (
        poisson_ops.logpdf_log_link(rate, count, lf),
        poisson_ops.dlogpdf_df_log(rate, count),
        poisson_ops.d2logpdf_df2_log(rate),
        poisson_ops.d3logpdf_df3_log(rate),
        poisson_ops.logpdf_link(rate, count, lf),
        poisson_ops.dlogpdf_dlink(rate, count),
        poisson_ops.d2logpdf_dlink2(rate, count),
        poisson_ops.d3logpdf_dlink3(rate, count),
    ):
        assert np.asarray(out).dtype == np.float64
    p = np.float32([0.2, 0.7])
    yb = np.float32([1.0, 0.0])
    for out in (
        bernoulli_ops.logpdf_link(p, yb),
        bernoulli_ops.dlogpdf_dlink(p, yb),
        bernoulli_ops.d2logpdf_dlink2(p, yb),
        bernoulli_ops.d3logpdf_dlink3(p, yb),
    ):
        assert np.asarray(out).dtype == np.float64


def test_poisson_class_delegates_to_ops():
    pois = GPy.likelihoods.Poisson()
    f, y, lf = _pois_f_inputs()
    np.testing.assert_array_equal(pois.logpdf(f, y), poisson_ops.logpdf_log_link(f, y, lf))
    np.testing.assert_array_equal(pois.dlogpdf_df(f, y), poisson_ops.dlogpdf_df_log(f, y))
    lam, yr, lfr = _pois_rate_inputs()
    np.testing.assert_array_equal(pois.logpdf_link(lam, yr), poisson_ops.logpdf_link(lam, yr, lfr))
    np.testing.assert_array_equal(pois.dlogpdf_dlink(lam, yr), poisson_ops.dlogpdf_dlink(lam, yr))


def test_bernoulli_class_delegates_to_ops():
    bern = GPy.likelihoods.Bernoulli()
    p, y = _bern_inputs("pm")
    np.testing.assert_array_equal(bern.logpdf_link(p, y), bernoulli_ops.logpdf_link(p, y))
    np.testing.assert_array_equal(bern.dlogpdf_dlink(p, y), bernoulli_ops.dlogpdf_dlink(p, y))
    np.testing.assert_array_equal(bern.d2logpdf_dlink2(p, y), bernoulli_ops.d2logpdf_dlink2(p, y))
    np.testing.assert_array_equal(bern.d3logpdf_dlink3(p, y), bernoulli_ops.d3logpdf_dlink3(p, y))


# ---------------------------------------------------------------- JAX


def test_jax_jit_matches_numpy_poisson_and_bernoulli():
    jax, jnp, jb = jax_backend()
    f, y, lf = _pois_f_inputs()
    lam, yr, lfr = _pois_rate_inputs()
    p, yb = _bern_inputs("pm")

    cases = [
        (partial(poisson_ops.logpdf_log_link, backend=jb), (f, y, lf)),
        (partial(poisson_ops.dlogpdf_dlink, backend=jb), (lam, yr)),
        (partial(poisson_ops.d3logpdf_dlink3, backend=jb), (lam, yr)),
        (partial(bernoulli_ops.dlogpdf_dlink, backend=jb), (p, yb)),
        (partial(bernoulli_ops.d3logpdf_dlink3, backend=jb), (p, yb)),
    ]
    numpy_fns = [
        poisson_ops.logpdf_log_link,
        poisson_ops.dlogpdf_dlink,
        poisson_ops.d3logpdf_dlink3,
        bernoulli_ops.dlogpdf_dlink,
        bernoulli_ops.d3logpdf_dlink3,
    ]
    for (jfn, args), nfn in zip(cases, numpy_fns, strict=True):
        got = jax.jit(jfn)(*[jnp.asarray(a) for a in args])
        expected = nfn(*args)
        np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-12, atol=1e-14)


def test_jax_grad_matches_derivative_ops():
    jax, jnp, jb = jax_backend()
    f, y, lf = _pois_f_inputs()
    grad_f = jax.grad(lambda z: jnp.sum(poisson_ops.logpdf_log_link(z, jnp.asarray(y), jnp.asarray(lf), backend=jb)))
    np.testing.assert_allclose(np.asarray(grad_f(jnp.asarray(f))), poisson_ops.dlogpdf_df_log(f, y), rtol=1e-10)

    p, yb = _bern_inputs("01")
    grad_p = jax.grad(lambda q: jnp.sum(bernoulli_ops.logpdf_link(q, jnp.asarray(yb), backend=jb)))
    np.testing.assert_allclose(np.asarray(grad_p(jnp.asarray(p))), bernoulli_ops.dlogpdf_dlink(p, yb), rtol=1e-10)
