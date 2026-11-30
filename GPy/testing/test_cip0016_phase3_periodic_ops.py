"""CIP-0016 Phase 3: standard periodic kernel ops parity.

NumPy checks run everywhere. JAX checks skip without JAX (``jax_backend``).
"""

import numpy as np
import pytest

import GPy
from GPy.kern.src import standard_periodic_ops as ops
from GPy.testing._jax_support import jax_backend

ARD_COMBOS = [(False, False), (True, False), (False, True), (True, True)]


def _kernel(d, ARD1, ARD2, seed=0):
    rng = np.random.RandomState(seed)
    variance = rng.uniform(0.5, 2.0)
    period = rng.uniform(0.8, 2.0, size=d if ARD1 else 1)
    lengthscale = rng.uniform(0.5, 1.5, size=d if ARD2 else 1)
    return GPy.kern.StdPeriodic(d, variance=variance, period=period, lengthscale=lengthscale, ARD1=ARD1, ARD2=ARD2)


def _params(k):
    return k.variance.values, k.period.values, k.lengthscale.values


def _data(n=7, m=5, d=2, seed=1):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    X2 = rng.randn(m, d)
    dL = rng.randn(n, n)
    dL2 = rng.randn(n, m)
    return X, X2, dL, dL2


# ---------------------------------------------------------------- NumPy: class parity


@pytest.mark.parametrize("ARD1,ARD2", ARD_COMBOS)
def test_K_matches_class(ARD1, ARD2):
    k = _kernel(2, ARD1, ARD2)
    X, X2, _, _ = _data()
    v, p, l = _params(k)
    np.testing.assert_allclose(ops.K(X, v, p, l), k.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ops.K(X, v, p, l, X2=X2), k.K(X, X2), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ARD1,ARD2", ARD_COMBOS)
def test_kdiag_matches_class(ARD1, ARD2):
    k = _kernel(2, ARD1, ARD2)
    X, _, _, _ = _data()
    np.testing.assert_allclose(ops.kdiag(X.shape[0], k.variance.values), k.Kdiag(X))


@pytest.mark.parametrize("ARD1,ARD2", ARD_COMBOS)
def test_gradients_X_matches_class(ARD1, ARD2):
    k = _kernel(2, ARD1, ARD2)
    X, X2, dL, dL2 = _data()
    v, p, l = _params(k)
    np.testing.assert_allclose(ops.gradients_X(dL, X, None, v, p, l), k.gradients_X(dL, X), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ops.gradients_X(dL2, X, X2, v, p, l), k.gradients_X(dL2, X, X2), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("ARD1,ARD2", ARD_COMBOS)
def test_update_gradients_full_wires_ops(ARD1, ARD2):
    k = _kernel(2, ARD1, ARD2)
    X, X2, dL, dL2 = _data()
    v, p, l = _params(k)
    for Xb, X2b, dLb in [(X, None, dL), (X, X2, dL2)]:
        k.update_gradients_full(dLb, Xb, X2b)
        expected = ops.gradients_params(dLb, Xb, X2b, v, p, l, ARD1=ARD1, ARD2=ARD2)
        np.testing.assert_allclose(k.variance.gradient, expected[0], rtol=1e-12)
        np.testing.assert_allclose(k.period.gradient, expected[1], rtol=1e-12)
        np.testing.assert_allclose(k.lengthscale.gradient, expected[2], rtol=1e-12)


@pytest.mark.parametrize("ARD1,ARD2", ARD_COMBOS)
def test_gradient_shapes_follow_ard_flags(ARD1, ARD2):
    k = _kernel(2, ARD1, ARD2)
    X, X2, dL, _ = _data()
    v, p, l = _params(k)
    _, dp, dl = ops.gradients_params(dL, X, None, v, p, l, ARD1=ARD1, ARD2=ARD2)
    assert np.shape(dp) == ((2,) if ARD1 else ())
    assert np.shape(dl) == ((2,) if ARD2 else ())


# ----------------------------------------------- NumPy: independent finite differences


def _loss(dL, X, X2, v, p, l):
    return np.sum(dL * ops.K(X, v, p, l, X2=X2))


@pytest.mark.parametrize("ARD1,ARD2", ARD_COMBOS)
@pytest.mark.parametrize("use_X2", [False, True])
def test_param_gradients_match_finite_differences(ARD1, ARD2, use_X2):
    k = _kernel(2, ARD1, ARD2)
    X, X2, dL, dL2 = _data()
    X2b = X2 if use_X2 else None
    dLb = dL2 if use_X2 else dL
    v, p, l = _params(k)
    dv, dp, dl = ops.gradients_params(dLb, X, X2b, v, p, l, ARD1=ARD1, ARD2=ARD2)

    eps = 1e-6

    def central_difference(arr, loss_of):
        """Central differences of ``loss_of(arr)`` with respect to each entry of ``arr``."""
        out = np.zeros(arr.shape)
        for i in np.ndindex(arr.shape):
            up, dn = arr.copy(), arr.copy()
            up[i] += eps
            dn[i] -= eps
            out[i] = (loss_of(up) - loss_of(dn)) / (2 * eps)
        return out

    # The variance is scalar; its gradient is the sum over the (1,)-shaped entry.
    fd_v = central_difference(v, lambda a: _loss(dLb, X, X2b, a, p, l))
    fd_p = central_difference(p, lambda a: _loss(dLb, X, X2b, v, a, l))
    fd_l = central_difference(l, lambda a: _loss(dLb, X, X2b, v, p, a))
    np.testing.assert_allclose(dv, fd_v.sum(), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(np.reshape(dp, -1), fd_p.reshape(-1), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(np.reshape(dl, -1), fd_l.reshape(-1), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("use_X2", [False, True])
def test_gradients_X_match_finite_differences(use_X2):
    k = _kernel(2, True, True)
    X, X2, dL, dL2 = _data()
    X2b = X2 if use_X2 else None
    dLb = dL2 if use_X2 else dL
    v, p, l = _params(k)
    g = ops.gradients_X(dLb, X, X2b, v, p, l)

    eps = 1e-6
    fd = np.zeros_like(X)
    for i in np.ndindex(X.shape):
        Xu, Xd = X.copy(), X.copy()
        Xu[i] += eps
        Xd[i] -= eps
        fd[i] = (_loss(dLb, Xu, X2b, v, p, l) - _loss(dLb, Xd, X2b, v, p, l)) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


def test_float32_inputs_return_float64():
    k = _kernel(2, False, False)
    X, X2, _, _ = _data()
    v, p, l = _params(k)
    K32 = ops.K(X.astype(np.float32), v, p, l)
    assert K32.dtype == np.float64
    np.testing.assert_allclose(K32, k.K(X), rtol=1e-5)
    assert ops.kdiag(3, v).dtype == np.float64


# ----------------------------------------------------------------- JAX parity


@pytest.mark.parametrize("ARD1,ARD2", ARD_COMBOS)
def test_jax_K_jit_matches_numpy(ARD1, ARD2):
    jax, jnp, backend = jax_backend()
    k = _kernel(2, ARD1, ARD2)
    X, X2, _, _ = _data()
    v, p, l = _params(k)
    f = jax.jit(lambda Xa, va, pa, la: ops.K(Xa, va, pa, la, X2=X2, backend=backend))
    got = np.asarray(f(jnp.asarray(X), jnp.asarray(v), jnp.asarray(p), jnp.asarray(l)))
    np.testing.assert_allclose(got, ops.K(X, v, p, l, X2=X2), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ARD1,ARD2", ARD_COMBOS)
def test_jax_param_gradients_match_numpy(ARD1, ARD2):
    jax, jnp, backend = jax_backend()
    k = _kernel(2, ARD1, ARD2)
    X, X2, dL, dL2 = _data()
    v, p, l = _params(k)
    dv_np, dp_np, dl_np = ops.gradients_params(dL2, X, X2, v, p, l, ARD1=ARD1, ARD2=ARD2)

    def loss(vv, pp, ll):
        return jnp.sum(jnp.asarray(dL2) * ops.K(jnp.asarray(X), vv, pp, ll, X2=jnp.asarray(X2), backend=backend))

    gv, gp, gl = jax.grad(loss, argnums=(0, 1, 2))(jnp.asarray(v), jnp.asarray(p), jnp.asarray(l))
    np.testing.assert_allclose(np.reshape(np.asarray(gv), -1), np.reshape(dv_np, -1), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.reshape(np.asarray(gp), -1), np.reshape(dp_np, -1), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.reshape(np.asarray(gl), -1), np.reshape(dl_np, -1), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("use_X2", [False, True])
def test_jax_gradients_X_matches_numpy(use_X2):
    jax, jnp, backend = jax_backend()
    k = _kernel(2, True, True)
    X, X2, dL, dL2 = _data()
    X2b = X2 if use_X2 else None
    dLb = dL2 if use_X2 else dL
    v, p, l = _params(k)
    got = ops.gradients_X(
        jnp.asarray(dLb), jnp.asarray(X), None if X2b is None else jnp.asarray(X2b), v, p, l, backend=backend
    )
    np.testing.assert_allclose(np.asarray(got), ops.gradients_X(dLb, X, X2b, v, p, l), rtol=1e-10, atol=1e-10)


def test_jax_kernel_gradient_at_zero_distance_is_finite():
    """The periodic kernel is smooth at r = 0, so the gradient w.r.t. X is finite there."""
    jax, jnp, backend = jax_backend()
    v, p, l = np.array([1.2]), np.array([1.0]), np.array([0.7])
    X = np.array([[0.3, -0.4], [0.3, -0.4]])  # identical rows: zero distance

    def total(Xa):
        return jnp.sum(ops.K(Xa, v, p, l, backend=backend))

    g = np.asarray(jax.grad(total)(jnp.asarray(X)))
    assert np.all(np.isfinite(g))
