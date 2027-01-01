"""CIP-0016 Phase 3: kernel families moved onto pure ops.

Covers the Cosine, Sinc, ExpQuadCosine, RatQuad, Linear, Poly, MLP, Bias,
White, Brownian, and Spline kernels. The class methods are checked against
finite differences of their own ``K``, so the wiring is tested end to end. The
primitives are checked directly against finite differences and, where possible,
against JAX (``jax_backend``; skipped when JAX is absent).
"""

import numpy as np
import pytest

import GPy
from GPy.kern.src import (
    brownian_ops,
    inner_product_ops,
    linear_ops,
    mlp_ops,
    relu_ops,
    spline_ops,
    stationary_cov_ops,
    stationary_variant_ops,
    static_ops,
    wiener_velocity_ops,
)
from GPy.testing._jax_support import jax_backend
from GPy.util.backend import NUMPY

# (name, factory, input_dim, supports gradients_X)
FAMILIES = [
    ("expquad", lambda: GPy.kern.ExpQuad(2, variance=1.2, lengthscale=1.1), 2, True),
    ("expquad_ard", lambda: GPy.kern.ExpQuad(2, variance=1.2, lengthscale=[0.9, 1.3], ARD=True), 2, True),
    # Already on stationary_cov_ops (CIP-000F Stage 2); included for coverage of the whole stationary surface.
    ("exponential", lambda: GPy.kern.Exponential(2, variance=1.0, lengthscale=1.2), 2, True),
    ("ou", lambda: GPy.kern.OU(2, variance=1.0, lengthscale=1.2), 2, True),
    ("matern32", lambda: GPy.kern.Matern32(2, variance=1.0, lengthscale=1.2), 2, True),
    ("matern52", lambda: GPy.kern.Matern52(2, variance=1.0, lengthscale=[0.9, 1.5], ARD=True), 2, True),
    ("cosine", lambda: GPy.kern.Cosine(2, variance=1.3, lengthscale=0.9), 2, True),
    ("cosine_ard", lambda: GPy.kern.Cosine(2, variance=1.3, lengthscale=[0.7, 1.2], ARD=True), 2, True),
    ("sinc", lambda: GPy.kern.Sinc(2, variance=0.8, lengthscale=1.4), 2, True),
    ("sinc_ard", lambda: GPy.kern.Sinc(2, variance=0.8, lengthscale=[1.1, 1.6], ARD=True), 2, True),
    ("expquadcos", lambda: GPy.kern.ExpQuadCosine(2, variance=1.1, lengthscale=1.3, period=1.7), 2, True),
    (
        "expquadcos_ard",
        lambda: GPy.kern.ExpQuadCosine(2, variance=1.1, lengthscale=[1.0, 1.4], period=1.7, ARD=True),
        2,
        True,
    ),
    ("ratquad", lambda: GPy.kern.RatQuad(2, variance=0.9, lengthscale=1.2, power=1.6), 2, True),
    (
        "ratquad_ard",
        lambda: GPy.kern.RatQuad(2, variance=0.9, lengthscale=[1.0, 1.5], power=1.6, ARD=True),
        2,
        True,
    ),
    ("linear", lambda: GPy.kern.Linear(2, variances=1.1), 2, True),
    ("linear_ard", lambda: GPy.kern.Linear(2, variances=[0.6, 1.4], ARD=True), 2, True),
    ("poly", lambda: GPy.kern.Poly(2, variance=1.2, scale=0.8, bias=0.5, order=3), 2, True),
    ("mlp", lambda: GPy.kern.MLP(2, variance=1.1, weight_variance=0.9, bias_variance=0.4), 2, True),
    (
        "mlp_ard",
        lambda: GPy.kern.MLP(2, variance=1.1, weight_variance=[0.8, 1.3], bias_variance=0.4, ARD=True),
        2,
        True,
    ),
    ("bias", lambda: GPy.kern.Bias(2, variance=1.7), 2, True),
    ("white", lambda: GPy.kern.White(2, variance=0.6), 2, True),
    ("brownian", lambda: GPy.kern.Brownian(1, variance=1.3), 1, True),
    ("spline", lambda: GPy.kern.Spline(1, variance=0.8, c=1.5), 1, True),
]
FAMILY_IDS = [f[0] for f in FAMILIES]


def _data(d, n=7, m=5, seed=1):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    X2 = rng.randn(m, d)
    dL = rng.randn(n, n)
    dL2 = rng.randn(n, m)
    return X, X2, dL, dL2


def _loss(kern, dL, X, X2):
    return np.sum(dL * kern.K(X, X2))


def _set_param(param, idx, value):
    param[idx] = value


# ------------------------------------------------- class vs finite differences


@pytest.mark.parametrize("name,factory,d,has_gradX", FAMILIES, ids=FAMILY_IDS)
@pytest.mark.parametrize("use_X2", [False, True])
def test_param_gradients_match_finite_differences(name, factory, d, has_gradX, use_X2):
    k = factory()
    X, X2, dL, dL2 = _data(d)
    X2b = X2 if use_X2 else None
    dLb = dL2 if use_X2 else dL
    k.update_gradients_full(dLb, X, X2b)

    eps = 1e-6
    for p in k.parameters:
        fd = np.zeros(p.shape)
        for idx in np.ndindex(p.shape):
            orig = p.values[idx].copy()
            _set_param(p, idx, orig + eps)
            up = _loss(k, dLb, X, X2b)
            _set_param(p, idx, orig - eps)
            dn = _loss(k, dLb, X, X2b)
            _set_param(p, idx, orig)
            fd[idx] = (up - dn) / (2 * eps)
        np.testing.assert_allclose(
            np.reshape(p.gradient, -1), fd.reshape(-1), rtol=1e-5, atol=1e-7, err_msg=f"{name}:{p.name}"
        )


@pytest.mark.parametrize("name,factory,d,has_gradX", FAMILIES, ids=FAMILY_IDS)
def test_kdiag_matches_diagonal_of_K(name, factory, d, has_gradX):
    k = factory()
    X, _, _, _ = _data(d)
    np.testing.assert_allclose(k.Kdiag(X), np.diag(k.K(X)), rtol=1e-12, atol=1e-12)


def test_expquad_matches_closed_form():
    k = GPy.kern.ExpQuad(2, variance=1.2, lengthscale=1.1)
    X, _, _, _ = _data(2)
    Xs = X / 1.1
    r2 = np.sum((Xs[:, None, :] - Xs[None, :, :]) ** 2, axis=-1)
    np.testing.assert_allclose(k.K(X), 1.2 * np.exp(-0.5 * r2), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "name,factory,d,has_gradX", [f for f in FAMILIES if f[3]], ids=[f[0] for f in FAMILIES if f[3]]
)
@pytest.mark.parametrize("use_X2", [False, True])
def test_gradients_X_match_finite_differences(name, factory, d, has_gradX, use_X2):
    k = factory()
    X, X2, dL, dL2 = _data(d)
    X2b = X2 if use_X2 else None
    dLb = dL2 if use_X2 else dL
    g = k.gradients_X(dLb, X, X2b)

    eps = 1e-6
    fd = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        Xu, Xd = X.copy(), X.copy()
        Xu[idx] += eps
        Xd[idx] -= eps
        fd[idx] = (_loss(k, dLb, Xu, X2b) - _loss(k, dLb, Xd, X2b)) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7, err_msg=name)


@pytest.mark.parametrize("order", [1, 2.5, 3])
def test_poly_diagonal_gradients_match_the_full_ones(order):
    """``Kdiag`` is the diagonal of ``K``, so its gradients are those for a diagonal ``dL_dK`` (CIP-0018)."""
    k = GPy.kern.Poly(2, variance=1.2, scale=0.8, bias=6.0, order=order)
    X, _, dL, _ = _data(2)
    d = np.diag(dL).copy()
    assert np.all(np.isfinite(k.K(X)))
    k.update_gradients_full(np.diag(d), X)
    full = k.gradient.copy()
    k.update_gradients_diag(d, X)
    np.testing.assert_allclose(k.gradient, full, rtol=1e-12)
    np.testing.assert_allclose(k.gradients_X_diag(d, X), k.gradients_X(np.diag(d), X), rtol=1e-12)


# ------------------------------------------------ primitives vs finite differences


def _fd_wrt(fn, value, eps=1e-6):
    return (fn(value + eps) - fn(value - eps)) / (2 * eps)


@pytest.mark.parametrize("r", [np.linspace(0.0, 1.5, 31), np.array([0.0, 1e-9, 1e-6, 0.2, 0.9])])
def test_stationary_variant_dk_dr_matches_finite_differences(r):
    v, p, power = 1.3, 1.7, 1.6
    cases = [
        (stationary_variant_ops.cosine_k_of_r, stationary_variant_ops.cosine_dk_dr, (v,)),
        (stationary_variant_ops.expquad_k_of_r, stationary_variant_ops.expquad_dk_dr, (v,)),
        (stationary_variant_ops.sinc_k_of_r, stationary_variant_ops.sinc_dk_dr, (v,)),
        (stationary_variant_ops.expquadcos_k_of_r, stationary_variant_ops.expquadcos_dk_dr, (v, p)),
        (stationary_variant_ops.ratquad_k_of_r, stationary_variant_ops.ratquad_dk_dr, (v, power)),
    ]
    eps = 1e-6
    for k_of_r, dk_dr, params in cases:
        analytic = dk_dr(r, *params)
        assert np.all(np.isfinite(analytic)), k_of_r.__name__
        fd = (k_of_r(r + eps, *params) - k_of_r(r - eps, *params)) / (2 * eps)
        np.testing.assert_allclose(analytic, fd, rtol=1e-5, atol=1e-6, err_msg=dk_dr.__name__)


def test_expquadcos_dk_dperiod_matches_finite_differences():
    r = np.linspace(0.0, 1.5, 21)
    v, p = 1.3, 1.7
    analytic = stationary_variant_ops.expquadcos_dk_dperiod(r, v, p)
    fd = _fd_wrt(lambda pp: stationary_variant_ops.expquadcos_k_of_r(r, v, pp), p)
    np.testing.assert_allclose(analytic, fd, rtol=1e-5, atol=1e-6)


def test_ratquad_dk_dpower_matches_finite_differences():
    r = np.linspace(0.0, 1.5, 21)
    v, power = 0.9, 1.6
    analytic = stationary_variant_ops.ratquad_dk_dpower(r, v, power)
    fd = _fd_wrt(lambda a: stationary_variant_ops.ratquad_k_of_r(r, v, a), power)
    np.testing.assert_allclose(analytic, fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "fn,args",
    [
        (stationary_variant_ops.cosine_k_of_r, (1.0,)),
        (stationary_variant_ops.expquad_k_of_r, (1.0,)),
        (stationary_variant_ops.sinc_k_of_r, (1.0,)),
        (stationary_variant_ops.expquadcos_k_of_r, (1.0, 1.0)),
        (stationary_variant_ops.ratquad_k_of_r, (1.0, 2.0)),
    ],
)
def test_stationary_variant_float32_inputs_return_float64(fn, args):
    r = np.linspace(0.0, 1.0, 6, dtype=np.float32).reshape(2, 3)
    out = fn(r, *args)
    assert out.dtype == np.float64


def test_float32_inputs_return_float64_for_other_families():
    X = np.random.RandomState(0).randn(4, 1).astype(np.float32)
    assert linear_ops.linear_K(X, np.ones(1), backend=NUMPY).dtype == np.float64
    assert brownian_ops.brownian_K(X, 1.0, backend=NUMPY).dtype == np.float64
    assert spline_ops.spline_K(X, 1.0, 1.0, backend=NUMPY).dtype == np.float64
    assert mlp_ops.mlp_K(X, 1.0, 1.0, 1.0, backend=NUMPY).dtype == np.float64
    assert static_ops.static_kdiag(3, 1.0, backend=NUMPY).dtype == np.float64


def test_sinc_derivative_is_finite_at_zero_and_small_angle():
    r = np.array([0.0, 1e-12, 1e-7])
    out = stationary_variant_ops.sinc_dk_dr(r, 1.0)
    assert np.all(np.isfinite(out))
    # sinc(2r) is flat at the origin, so its derivative vanishes there and is O(r) nearby.
    np.testing.assert_allclose(out, -4.0 * np.pi**2 * r / 3.0, atol=1e-6)


# ----------------------------------------------------------------- JAX parity


def _jit_matches_numpy(fn, args, rtol=1e-12, atol=1e-12):
    """``fn(backend, *args)`` evaluated under ``jax.jit`` matches NumPy."""
    jax, jnp, backend = jax_backend()
    expected = fn(NUMPY, *args)
    jax_args = [jnp.asarray(a) if isinstance(a, np.ndarray) else a for a in args]
    got = jax.jit(lambda *a: fn(backend, *a))(*jax_args)
    np.testing.assert_allclose(np.asarray(got), expected, rtol=rtol, atol=atol)


def test_jax_stationary_variant_primitives_match_numpy():
    r = np.linspace(0.0, 1.5, 12).reshape(3, 4)
    _jit_matches_numpy(lambda be, rr, v: stationary_variant_ops.cosine_k_of_r(rr, v, backend=be), (r, 1.3))
    _jit_matches_numpy(lambda be, rr, v: stationary_variant_ops.expquad_dk_dr(rr, v, backend=be), (r, 1.3))
    _jit_matches_numpy(lambda be, rr, v: stationary_variant_ops.sinc_dk_dr(rr, v, backend=be), (r, 1.3))
    _jit_matches_numpy(
        lambda be, rr, v, p: stationary_variant_ops.expquadcos_dk_dperiod(rr, v, p, backend=be), (r, 1.3, 1.7)
    )
    _jit_matches_numpy(
        lambda be, rr, v, a: stationary_variant_ops.ratquad_dk_dpower(rr, v, a, backend=be), (r, 0.9, 1.6)
    )


@pytest.mark.parametrize(
    "ops,name,args",
    [
        (stationary_cov_ops, "exponential", ()),
        (stationary_cov_ops, "matern32", ()),
        (stationary_cov_ops, "matern52", ()),
        (stationary_variant_ops, "cosine", ()),
        (stationary_variant_ops, "expquad", ()),
        (stationary_variant_ops, "sinc", ()),
        (stationary_variant_ops, "expquadcos", (1.7,)),
        (stationary_variant_ops, "ratquad", (1.6,)),
    ],
)
def test_jax_second_derivatives_for_distance_match_autodiff(ops, name, args):
    """CIP-0018 Phase 3: ``dk2_drdr`` equals ``jax.grad`` of ``dk_dr``."""
    jax, jnp, backend = jax_backend()
    r = np.array([1e-3, 0.01, 0.1, 0.4, 0.9, 2.3])
    second = getattr(ops, f"{name}_dk2_drdr")
    first = getattr(ops, f"{name}_dk_dr")
    _jit_matches_numpy(lambda be, rr: second(rr, 1.3, *args, backend=be), (r,))
    auto = jax.grad(lambda rr: jnp.sum(first(rr, 1.3, *args, backend=backend)))(jnp.asarray(r))
    np.testing.assert_allclose(auto, second(r, 1.3, *args), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("name", ["mlp", "poly"])
def test_jax_inner_product_second_gradients_match_autodiff(name):
    """CIP-0018 Phase 3: the derivative for both inputs equals ``jax.jacobian`` of the gradient."""
    jax, jnp, backend = jax_backend()
    X, X2, _, _ = _data(2)
    w = np.array([0.8, 1.3])

    def K(X, X2):
        if name == "mlp":
            return mlp_ops.mlp_K(X, 1.1, w, 0.4, X2=X2, backend=backend)
        s = inner_product_ops.inner_product(X, X2, w, backend=backend)
        return linear_ops.poly_k(s, 1.1, 6.0, 3, backend=backend)

    def second(be, X, X2):
        s = inner_product_ops.inner_product(X, X2, w, backend=be)
        if name == "mlp":
            p = inner_product_ops.squared_norm(X, w, backend=be)[:, None]
            q = inner_product_ops.squared_norm(X2, w, backend=be)[None, :]
            d2k = mlp_ops.mlp_second_derivatives(s, p, q, 1.1, 0.4, backend=be)
        else:
            args = (1.1, 6.0, 3)
            d2k = (linear_ops.poly_dk_ds(s, *args, backend=be), linear_ops.poly_d2k_ds2(s, *args, backend=be))
            d2k += (None, None, None)
        return inner_product_ops.second_gradients_X(*d2k, X, X2, w, backend=be)

    _jit_matches_numpy(second, (X, X2), rtol=1e-10)
    one = jax.jacfwd(jax.grad(lambda x, y: K(x[None, :], y[None, :])[0, 0]), argnums=1)
    auto = jax.vmap(jax.vmap(one, (None, 0)), (0, None))(jnp.asarray(X), jnp.asarray(X2))
    np.testing.assert_allclose(auto, second(NUMPY, X, X2), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("ARD", [False, True])
def test_jax_linear_and_poly_K_match_numpy(ARD):
    X, X2, _, _ = _data(2)
    v = np.array([0.6, 1.4]) if ARD else np.array([1.1])
    _jit_matches_numpy(lambda be, XX, vv: linear_ops.linear_K(XX, vv, ARD=ARD, backend=be), (X, v))
    _jit_matches_numpy(lambda be, XX, XX2, vv: linear_ops.linear_K(XX, vv, X2=XX2, ARD=ARD, backend=be), (X, X2, v))
    _jit_matches_numpy(lambda be, XX, XX2: linear_ops.poly_K(XX, 1.2, 0.8, 0.5, 3, X2=XX2, backend=be), (X, X2))


@pytest.mark.parametrize("X2_given", [False, True])
def test_jax_brownian_spline_bias_white_K_match_numpy(X2_given):
    X, X2, _, _ = _data(1)
    XX2 = X2 if X2_given else None
    _jit_matches_numpy(lambda be, XX, v, XX2_: brownian_ops.brownian_K(XX, v, X2=XX2_, backend=be), (X, 1.3, XX2))
    _jit_matches_numpy(
        lambda be, XX, v, c, XX2_: spline_ops.spline_K(XX, v, c, X2=XX2_, backend=be), (X, 0.8, 1.5, XX2)
    )
    _jit_matches_numpy(lambda be, v: static_ops.bias_K(4, 3, v, backend=be), (1.7,))
    _jit_matches_numpy(lambda be, v: static_ops.white_K(4, 4, v, True, backend=be), (0.6,))


@pytest.mark.parametrize("ARD", [False, True])
@pytest.mark.parametrize("X2_given", [False, True])
def test_jax_mlp_K_and_kdiag_match_numpy(ARD, X2_given):
    X, X2, _, _ = _data(2)
    w = np.array([0.8, 1.3]) if ARD else np.array([0.9])
    XX2 = X2 if X2_given else None
    _jit_matches_numpy(
        lambda be, XX, v, ww, b, XX2_: mlp_ops.mlp_K(XX, v, ww, b, X2=XX2_, backend=be),
        (X, np.array([1.1]), w, np.array([0.4]), XX2),
    )
    _jit_matches_numpy(
        lambda be, XX, v, ww, b: mlp_ops.mlp_kdiag(XX, v, ww, b, backend=be),
        (X, np.array([1.1]), w, np.array([0.4])),
    )


@pytest.mark.parametrize("X2_given", [False, True])
def test_jax_poly_gradients_match_autodiff(X2_given):
    """Analytic Poly gradients equal ``jax.grad`` of ``sum(dL * K)`` and ``sum(dL * Kdiag)``."""
    jax, jnp, backend = jax_backend()
    X, X2, dL, dL2 = _data(2)
    XX2 = X2 if X2_given else None
    dLb = dL2 if X2_given else dL
    d = np.diag(dL).copy()
    params = [np.array([p]) for p in (1.2, 0.8, 0.5)]
    args = [jnp.asarray(a) for a in (*params, X)]

    def loss(v, s, b, XX):
        return jnp.sum(jnp.asarray(dLb) * linear_ops.poly_K(XX, v, s, b, 3, X2=XX2, backend=backend))

    def loss_diag(v, s, b, XX):
        return jnp.sum(jnp.asarray(d) * linear_ops.poly_kdiag(XX, v, s, b, 3, backend=backend))

    full = (
        *linear_ops.poly_gradients_params(dLb, X, XX2, *params, 3),
        linear_ops.poly_gradients_X(dLb, X, XX2, *params, 3),
    )
    diag = (
        *linear_ops.poly_gradients_params_diag(d, X, *params, 3),
        linear_ops.poly_gradients_X_diag(d, X, *params, 3),
    )
    for fn, analytic in ((loss, full), (loss_diag, diag)):
        for auto, ours in zip(jax.grad(fn, argnums=(0, 1, 2, 3))(*args), analytic, strict=True):
            np.testing.assert_allclose(np.reshape(auto, -1), np.reshape(ours, -1), rtol=1e-10, atol=1e-10)
    _jit_matches_numpy(
        lambda be, L, XX: linear_ops.poly_gradients_X(L, XX, XX2, *params, 3, backend=be), (jnp.asarray(dLb), X)
    )


@pytest.mark.parametrize("ARD", [False, True])
@pytest.mark.parametrize("X2_given", [False, True])
def test_jax_inner_product_gradients_match_autodiff(ARD, X2_given):
    """The shared gradients equal ``jax.grad`` for a covariance that uses ``s`` alone (CIP-0021)."""
    jax, jnp, backend = jax_backend()
    X, X2, dL, dL2 = _data(2)
    XX2 = X2 if X2_given else None
    dLb = dL2 if X2_given else dL
    w = np.array([0.8, 1.3]) if ARD else np.array([0.9])

    def loss(ww, XX):
        return jnp.sum(jnp.asarray(dLb) * jnp.sin(inner_product_ops.inner_product(XX, XX2, ww, backend=backend)))

    C = dLb * np.cos(inner_product_ops.inner_product(X, XX2, w))
    dw, dX = jax.grad(loss, argnums=(0, 1))(jnp.asarray(w), jnp.asarray(X))
    ours = inner_product_ops.gradients_weights(C, X, XX2, ARD=ARD)
    np.testing.assert_allclose(np.reshape(dw, -1), np.reshape(ours, -1), rtol=1e-10)
    np.testing.assert_allclose(dX, inner_product_ops.gradients_X(C, X, XX2, w), rtol=1e-10, atol=1e-12)
    _jit_matches_numpy(
        lambda be, CC, XX: inner_product_ops.gradients_X(CC, XX, XX2, w, backend=be), (jnp.asarray(C), X)
    )


@pytest.mark.parametrize("ARD", [False, True])
@pytest.mark.parametrize("X2_given", [False, True])
def test_jax_mlp_gradients_match_autodiff(ARD, X2_given):
    """Analytic MLP gradients equal ``jax.grad`` of ``sum(dL * K)``."""
    jax, jnp, backend = jax_backend()
    X, X2, dL, dL2 = _data(2)
    w = np.array([0.8, 1.3]) if ARD else np.array([0.9])
    v, b = np.array([1.1]), np.array([0.4])
    XX2 = X2 if X2_given else None
    dLb = dL2 if X2_given else dL
    dvar, dw, db, dX, dX2 = mlp_ops.mlp_gradients(dLb, X, XX2, v, w, b, ARD=ARD, backend=NUMPY)

    if X2_given:

        def loss(vv, ww, bb, XX, XX2_):
            return jnp.sum(jnp.asarray(dLb) * mlp_ops.mlp_K(XX, vv, ww, bb, X2=XX2_, backend=backend))

        argnums = (0, 1, 2, 3, 4)
        args = [jnp.asarray(v), jnp.asarray(w), jnp.asarray(b), jnp.asarray(X), jnp.asarray(X2)]
    else:

        def loss(vv, ww, bb, XX):
            return jnp.sum(jnp.asarray(dLb) * mlp_ops.mlp_K(XX, vv, ww, bb, backend=backend))

        argnums = (0, 1, 2, 3)
        args = [jnp.asarray(v), jnp.asarray(w), jnp.asarray(b), jnp.asarray(X)]

    grads = jax.grad(loss, argnums=argnums)(*args)
    np.testing.assert_allclose(np.reshape(np.asarray(grads[0]), -1), np.reshape(dvar, -1), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.reshape(np.asarray(grads[1]), -1), np.reshape(dw, -1), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.reshape(np.asarray(grads[2]), -1), np.reshape(db, -1), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(grads[3]), dX, rtol=1e-10, atol=1e-10)
    if X2_given:
        np.testing.assert_allclose(np.asarray(grads[4]), dX2, rtol=1e-10, atol=1e-10)


def _relu_K(X, X2, v, w, b, backend):
    s = inner_product_ops.inner_product(X, X2, w, backend=backend)
    p = inner_product_ops.squared_norm(X, w, backend=backend)
    q = p if X2 is None else inner_product_ops.squared_norm(X2, w, backend=backend)
    return relu_ops.relu_k(s, p, q, v, b, backend=backend)


@pytest.mark.parametrize("X2_given", [False, True])
def test_jax_relu_K_and_kdiag_match_numpy(X2_given):
    X, X2, _, _ = _data(2)
    v, w, b = np.array([1.1]), np.array([0.8, 1.3]), np.array([0.4])
    XX2 = X2 if X2_given else None
    _jit_matches_numpy(lambda be, XX, XX2_, vv: _relu_K(XX, XX2_, vv, w, b, be), (X, XX2, v))
    _jit_matches_numpy(lambda be, p, vv: relu_ops.relu_k_diag(p, vv, b, backend=be), (np.square(X[:, 0]), v))


def test_jax_relu_gradients_match_autodiff():
    """Two sets of inputs: autodiff of the square root is not finite where they are equal."""
    jax, jnp, backend = jax_backend()
    X, X2, _, dL = _data(2)
    k = GPy.kern.ReLU(2, variance=1.1, weight_variance=[0.8, 1.3], bias_variance=0.4, ARD=True)
    k.update_gradients_full(dL, X, X2)
    dX, dX2 = k.gradients_X(dL, X, X2), k.gradients_X(dL.T, X2, X)

    def loss(v, w, b, XX, XX2):
        return jnp.sum(jnp.asarray(dL) * _relu_K(XX, XX2, v, w, b, backend))

    args = [jnp.asarray(a) for a in (np.array([1.1]), np.array([0.8, 1.3]), np.array([0.4]), X, X2)]
    dv, dw, db, jX, jX2 = map(np.asarray, jax.grad(loss, argnums=(0, 1, 2, 3, 4))(*args))
    np.testing.assert_allclose(np.concatenate([dv, dw, db]), k.gradient, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(jX, dX, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(jX2, dX2, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("X2_given", [False, True])
def test_jax_spline_gradients_match_autodiff(X2_given):
    jax, jnp, backend = jax_backend()
    X, X2, dL, dL2 = _data(1)
    XX2 = X2 if X2_given else None
    dLb = dL2 if X2_given else dL
    v, c = 0.8, 1.5
    d_v, d_c = spline_ops.spline_gradients_params(dLb, X, XX2, v, c, backend=NUMPY)

    def loss(vv, cc):
        return jnp.sum(
            jnp.asarray(dLb)
            * spline_ops.spline_K(jnp.asarray(X), vv, cc, X2=None if XX2 is None else jnp.asarray(XX2), backend=backend)
        )

    gv, gc = jax.grad(loss, argnums=(0, 1))(jnp.asarray(v), jnp.asarray(c))
    np.testing.assert_allclose(float(gv), d_v, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(float(gc), d_c, rtol=1e-10, atol=1e-10)


# (K, Kdiag, parameter gradients, diagonal parameter gradients, gradients_X, gradients_X_diag, parameters)
ONE_DIMENSIONAL = {
    "brownian": (
        lambda X, X2, v, be: brownian_ops.brownian_K(X, v, X2=X2, backend=be),
        lambda X, v, be: brownian_ops.brownian_kdiag(X, v, backend=be),
        lambda dL, X, X2, v, be: brownian_ops.brownian_gradient_variance(dL, X, X2, backend=be),
        lambda dL, X, v, be: brownian_ops.brownian_gradient_variance_diag(dL, X, backend=be),
        brownian_ops.brownian_gradients_X,
        brownian_ops.brownian_gradients_X_diag,
        (1.3,),
    ),
    "wiener_velocity": (
        lambda X, X2, v, be: wiener_velocity_ops.wiener_velocity_K(X, v, X2=X2, backend=be),
        lambda X, v, be: wiener_velocity_ops.wiener_velocity_kdiag(X, v, backend=be),
        lambda dL, X, X2, v, be: wiener_velocity_ops.wiener_velocity_gradient_variance(dL, X, X2, backend=be),
        lambda dL, X, v, be: wiener_velocity_ops.wiener_velocity_gradient_variance_diag(dL, X, backend=be),
        wiener_velocity_ops.wiener_velocity_gradients_X,
        wiener_velocity_ops.wiener_velocity_gradients_X_diag,
        (1.3,),
    ),
    "spline": (
        lambda X, X2, v, c, be: spline_ops.spline_K(X, v, c, X2=X2, backend=be),
        lambda X, v, c, be: spline_ops.spline_kdiag(X, v, c, backend=be),
        lambda dL, X, X2, v, c, be: spline_ops.spline_gradients_params(dL, X, X2, v, c, backend=be),
        lambda dL, X, v, c, be: spline_ops.spline_gradients_params_diag(dL, X, v, c, backend=be),
        spline_ops.spline_gradients_X,
        spline_ops.spline_gradients_X_diag,
        (0.8, 1.5),
    ),
}


@pytest.mark.parametrize("name", ONE_DIMENSIONAL)
@pytest.mark.parametrize("X2_given", [False, True])
def test_jax_one_dimensional_kernel_gradients_match_autodiff(name, X2_given):
    """CIP-0018 Phase 1: the gradients equal ``jax.grad``, and give the same values under ``jax.jit``."""
    jax, jnp, backend = jax_backend()
    K, kdiag, grad_params, grad_params_diag, grad_X, grad_X_diag, params = ONE_DIMENSIONAL[name]
    X, X2, dL, dL2 = _data(1)
    XX2 = X2 if X2_given else None
    dLb = dL2 if X2_given else dL
    d = np.diag(dL).copy()
    argnums = tuple(range(len(params) + 1))

    def loss(XX, *p):
        return jnp.sum(jnp.asarray(dLb) * K(XX, XX2, *p, backend))

    def loss_diag(XX, *p):
        return jnp.sum(jnp.asarray(d) * kdiag(XX, *p, backend))

    def full(be, XX):
        return grad_X(dLb, XX, XX2, *params, backend=be)

    def diag(be, XX):
        return grad_X_diag(d, XX, *params, backend=be)

    _jit_matches_numpy(full, (X,))
    _jit_matches_numpy(diag, (X,))
    cases = (
        (loss, full(NUMPY, X), grad_params(dLb, X, XX2, *params, NUMPY)),
        (loss_diag, diag(NUMPY, X), grad_params_diag(d, X, *params, NUMPY)),
    )
    for fn, for_X, for_params in cases:
        auto_X, *auto_params = jax.grad(fn, argnums=argnums)(jnp.asarray(X), *params)
        np.testing.assert_allclose(auto_X, for_X, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(auto_params, np.reshape(for_params, -1), rtol=1e-10, atol=1e-10)
