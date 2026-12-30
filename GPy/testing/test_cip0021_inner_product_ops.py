"""CIP-0021 Phase 2: functions shared by the inner-product kernels.

The Linear, Poly and MLP functions are compared with values saved before they were
moved onto ``inner_product_ops`` (``fixtures/cip0021_inner_product_kernels.npz``).
The shared functions are also checked against finite differences for a function that
uses the inner product and both norms. JAX parity is in
``test_cip0016_phase3_kernel_families_ops.py``.
"""

from pathlib import Path

import numpy as np
import pytest

from GPy.kern.src import inner_product_ops as ip
from GPy.kern.src import linear_ops, mlp_ops

FIXTURE = Path(__file__).parent / "fixtures" / "cip0021_inner_product_kernels.npz"
WEIGHTS = {"iso": np.array([0.7]), "ard": np.array([0.5, 1.3])}


def _inputs():
    rng = np.random.default_rng(0)
    X, X2 = rng.normal(size=(5, 2)) + 0.5, rng.normal(size=(3, 2))
    return X, X2, rng.normal(size=(5, 5)), rng.normal(size=(5, 3)), rng.normal(size=5)


def kernel_values():
    """Every covariance and gradient of the three kernels, by name."""
    X, X2, dL, dL2, d = _inputs()
    out = {}
    for x2_name, XX2, L in (("sym", None, dL), ("x2", X2, dL2)):
        for w_name, w in WEIGHTS.items():
            ARD = w_name == "ard"
            tag = f"{x2_name}_{w_name}"
            out[f"linear_{tag}"] = [
                linear_ops.linear_K(X, w, X2=XX2, ARD=ARD),
                linear_ops.linear_gradients_params(L, X, XX2, w, ARD=ARD),
                linear_ops.linear_gradients_X(L, X, XX2, w),
                linear_ops.linear_kdiag(X, w),
            ]
            out[f"mlp_{tag}"] = [
                mlp_ops.mlp_K(X, 1.3, w, 0.6, X2=XX2),
                *mlp_ops.mlp_gradients(L, X, XX2, 1.3, w, 0.6, ARD=ARD),
                mlp_ops.mlp_kdiag(X, 1.3, w, 0.6),
                *mlp_ops.mlp_gradients_diag(d, X, 1.3, w, 0.6, ARD=ARD),
            ]
        for order in (1, 3):
            params = (1.3, 0.8, 0.5, order)
            out[f"poly_{x2_name}_{order}"] = [
                linear_ops.poly_K(X, *params, X2=XX2),
                *linear_ops.poly_gradients_params(L, X, XX2, *params),
                linear_ops.poly_gradients_X(L, X, XX2, *params),
                linear_ops.poly_kdiag(X, *params),
                *linear_ops.poly_gradients_params_diag(d, X, *params),
                linear_ops.poly_gradients_X_diag(d, X, *params),
            ]
    return {name: np.concatenate([np.ravel(v) for v in values]) for name, values in out.items()}


def test_values_unchanged_by_the_shared_functions():
    values = kernel_values()
    with np.load(FIXTURE) as saved:
        assert sorted(saved.files) == sorted(values)
        for name in saved.files:
            np.testing.assert_allclose(values[name], saved[name], rtol=1e-12, atol=1e-13, err_msg=name)


@pytest.mark.parametrize("weights", WEIGHTS.values(), ids=WEIGHTS)
def test_inner_product_is_symmetric(weights):
    X = np.random.default_rng(1).normal(size=(40, 2))
    s = ip.inner_product(X, None, weights)
    np.testing.assert_array_equal(s, s.T)
    np.testing.assert_allclose(np.diag(s), ip.squared_norm(X, weights), rtol=1e-12)


# K = s^2 + p q^2, chosen so that K uses s, p and q and is not symmetric in p and q.


def _K(X, X2, w):
    s = ip.inner_product(X, X2, w)
    p = ip.squared_norm(X, w)
    q = p if X2 is None else ip.squared_norm(X2, w)
    return s**2 + p[:, None] * q[None, :] ** 2, s, p, q


def _central(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        up, dn = x.copy(), x.copy()
        up[i] += eps
        dn[i] -= eps
        g[i] = (f(up) - f(dn)) / (2 * eps)
    return g


@pytest.mark.parametrize("X2_given", [False, True])
@pytest.mark.parametrize("ARD", [False, True])
def test_shared_gradients_match_finite_differences(ARD, X2_given):
    X, X2, dL, dL2, _ = _inputs()
    X2, dL = (X2, dL2) if X2_given else (None, dL)
    w = WEIGHTS["ard" if ARD else "iso"]
    _, s, p, q = _K(X, X2, w)
    C = dL * 2.0 * s
    a = np.sum(dL * q[None, :] ** 2, axis=1)
    d = np.sum(dL * 2.0 * p[:, None] * q[None, :], axis=0)

    def loss(XX, XX2, ww):
        return np.sum(dL * _K(XX, XX2, ww)[0])

    dw = ip.gradients_weights(C, X, X2, a, d, ARD=ARD)
    np.testing.assert_allclose(np.reshape(dw, -1), _central(lambda v: loss(X, X2, v), w), rtol=1e-6)
    np.testing.assert_allclose(
        ip.gradients_X(C, X, X2, w, a, d), _central(lambda v: loss(v, X2, w), X), rtol=1e-6, atol=1e-7
    )
    if X2_given:
        np.testing.assert_allclose(
            ip.gradients_X(C.T, X2, X, w, d, a), _central(lambda v: loss(X, v, w), X2), rtol=1e-6, atol=1e-7
        )


@pytest.mark.parametrize("ARD", [False, True])
def test_shared_diagonal_gradients_match_finite_differences(ARD):
    X, _, _, _, dL = _inputs()
    w = WEIGHTS["ard" if ARD else "iso"]

    def loss(XX, ww):
        p = ip.squared_norm(XX, ww)
        return np.sum(dL * (p**2 + p**3))

    p = ip.squared_norm(X, w)
    c = dL * (2.0 * p + 3.0 * p**2)
    dw = ip.gradients_weights_diag(c, X, ARD=ARD)
    np.testing.assert_allclose(np.reshape(dw, -1), _central(lambda v: loss(X, v), w), rtol=1e-6)
    np.testing.assert_allclose(ip.gradients_X_diag(c, X, w), _central(lambda v: loss(v, w), X), rtol=1e-6, atol=1e-7)
