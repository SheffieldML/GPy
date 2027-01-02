# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
"""CIP-0013: sparse_linalg tokens, LQ factor, VarDTC/FITC mode parity."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import lapack

import GPy
from GPy.util.backend import NUMPY
from GPy.util.sparse_linalg import (
    parse_sparse_linalg,
    lq_factor,
    lq_adjoint,
    factor_I_plus_AA,
    lq_identity_factor,
)


def test_parse_sparse_linalg_canonical_and_aliases():
    assert parse_sparse_linalg("lq") == "lq"
    assert parse_sparse_linalg("STABLE") == "stable"
    assert parse_sparse_linalg("chol") == "stable"
    assert parse_sparse_linalg("StableFactor") == "stable"
    assert parse_sparse_linalg("gram") == "legacy"
    with pytest.raises(ValueError, match="sparse_linalg"):
        parse_sparse_linalg("bogus")
    with pytest.raises(TypeError, match="sparse_linalg must be a string"):
        parse_sparse_linalg(1)  # type: ignore[arg-type]


def test_lq_factor_rejects_tall_matrix():
    with pytest.raises(ValueError, match="wide matrix"):
        lq_factor(np.eye(5, 3))


def test_lq_factor_matches_gram_chol():
    rng = np.random.default_rng(0)
    m, n = 5, 40
    F = rng.normal(size=(m, n)) / np.sqrt(n)
    L, Q = lq_factor(np.hstack([np.eye(m), F]))
    B = np.eye(m) + F @ F.T
    Lc = np.linalg.cholesky(B)
    assert np.allclose(L @ L.T, B, atol=1e-12)
    assert np.allclose(L @ Q, np.hstack([np.eye(m), F]), atol=1e-12)
    assert np.allclose(np.abs(np.diag(L)), np.abs(np.diag(Lc)), atol=1e-12)


def test_lq_adjoint_finite_difference():
    rng = np.random.default_rng(1)
    m, n = 4, 12
    W = rng.normal(size=(m, n))
    # Skip sign flips so the (L, Q) map is locally smooth for FD.
    L, Q = lq_factor(W, normalize_signs=False)

    def phi(L_, Q_):
        return float(np.sum(L_) + np.sum(Q_))

    Lbar = np.ones_like(L)
    Qbar = np.ones_like(Q)
    Wbar = lq_adjoint(L, Q, Lbar, Qbar)
    eps = 1e-7
    num = np.zeros_like(W)
    for i in range(m):
        for j in range(n):
            Wp = W.copy()
            Wm = W.copy()
            Wp[i, j] += eps
            Wm[i, j] -= eps
            num[i, j] = (phi(*lq_factor(Wp, normalize_signs=False)) - phi(*lq_factor(Wm, normalize_signs=False))) / (
                2 * eps
            )
    assert np.allclose(Wbar, num, rtol=1e-4, atol=1e-5)


def _whitened_features(m, n, beta):
    """sqrt(beta) Lm^{-1} Kmn for a smooth kernel: the matrix the sparse models factorise."""
    X = np.linspace(-3, 3, n)[:, None]
    Z = np.linspace(-3, 3, m)[:, None]
    Lm = np.linalg.cholesky(np.exp(-0.5 * (Z - Z.T) ** 2) + 1e-8 * np.eye(m))
    return np.sqrt(beta) * np.linalg.solve(Lm, np.exp(-0.5 * (Z - X.T) ** 2))


@pytest.mark.parametrize("m,n", [(1, 30), (8, 60), (40, 300), (40, 10), (33, 33)])
@pytest.mark.parametrize("beta", [1e-4, 1.0, 1e4, 1e8, 1e12, 1e16])
def test_lq_identity_factor_matches_householder(m, n, beta):
    # The range of beta covers CholeskyQR2 (small) and the Householder fallback (large).
    F = _whitened_features(m, n, beta)
    F0 = F.copy()
    A = F @ F.T
    A0 = A.copy()
    L = lq_identity_factor(F, A)
    Lh, _ = lq_factor(np.hstack([np.eye(m), F]))
    assert np.array_equal(F, F0) and np.array_equal(A, A0)
    assert np.array_equal(L, np.tril(L))
    assert np.all(np.diag(L) > 0)
    # Each row of L has the norm of that row of [I, F]: compare relative to it.
    scale = np.sqrt(1.0 + np.sum(F**2, axis=1))[:, None]
    assert np.max(np.abs(L @ L.T - np.eye(m) - A) / (scale * scale.T)) < 1e-14 * (m + n)
    logdet, logdet_h = (2 * np.sum(np.log(np.diag(x))) for x in (L, Lh))
    # Both factors carry rounding error proportional to cond([I, F]), here below sqrt(trace(I + A)).
    cond = np.sqrt(m + np.trace(A))
    assert abs(logdet - logdet_h) < 1e-15 * (m + n) * cond


def test_lq_identity_factor_against_high_precision():
    mp = pytest.importorskip("mpmath")
    m = 8
    with mp.workdps(60):
        for beta in (1e1, 1e6, 1e10, 1e16):
            F = _whitened_features(m, 60, beta)
            Fm = mp.matrix(F.tolist())
            exact = np.array(mp.cholesky(mp.eye(m) + Fm * Fm.T).tolist(), dtype=float)
            L = lq_identity_factor(F, F @ F.T)
            assert np.max(np.abs(L - exact) / np.diag(exact)) < 1e-14


def test_factor_I_plus_AA_without_Q():
    F = np.random.default_rng(3).normal(size=(5, 40))
    L, A, Q = factor_I_plus_AA(F, "lq")
    L2, A2, Q2 = factor_I_plus_AA(F, "lq", return_Q=False)
    assert Q.shape == (5, 45) and Q2 is None
    assert np.array_equal(A, A2)
    assert np.allclose(L, L2, rtol=0, atol=1e-13)


def _numpy_without_lq_identity():
    """A backend that, like JAX, is not the numpy module and has no ``lq_identity``."""
    return NUMPY._replace(xp=SimpleNamespace(**vars(np)), lq_identity=None)


def test_lq_identity_factor_generic_backend():
    F = np.random.default_rng(5).normal(size=(6, 50))
    L = lq_identity_factor(F, F @ F.T, backend=_numpy_without_lq_identity())
    np.testing.assert_allclose(L, lq_identity_factor(F, F @ F.T), rtol=0, atol=1e-13)


@pytest.mark.parametrize("failing_call", [1, 2])
def test_lq_identity_factor_survives_a_failed_cholesky(monkeypatch, failing_call):
    """If either Cholesky factorisation reports failure, Householder QR gives the answer."""
    from GPy.util import backend

    calls = []

    def dpotrf(*args, **kwargs):
        calls.append(1)
        L, info = lapack.dpotrf(*args, **kwargs)
        return (np.full_like(L, np.nan), 1) if len(calls) == failing_call else (L, info)

    F = np.random.default_rng(6).normal(size=(6, 50))
    expected = lq_factor(np.hstack([np.eye(6), F]))[0]
    monkeypatch.setattr(backend, "lapack", SimpleNamespace(dpotrf=dpotrf, dtrtri=lapack.dtrtri, dtpqrt=lapack.dtpqrt))
    L = lq_identity_factor(F, F @ F.T)
    assert len(calls) == failing_call
    np.testing.assert_allclose(L, expected, rtol=0, atol=1e-13)


def test_safe_sqrt_is_the_same_for_numpy_and_other_backends():
    from GPy.kern.src.stationary_ops import _safe_sqrt

    r2 = np.concatenate([[0.0, -1e-3, np.nan, np.inf, 5e-324], np.random.default_rng(8).exponential(size=1000)])
    np.testing.assert_array_equal(_safe_sqrt(r2, np), _safe_sqrt(r2, _numpy_without_lq_identity().xp))


def test_factor_I_plus_AA_legacy_raises():
    F = np.eye(3, 5)
    with pytest.raises(NotImplementedError, match="legacy"):
        factor_I_plus_AA(F, "legacy")


def test_vardtc_lq_matches_stable_ll():
    rng = np.random.default_rng(2)
    N, M, Q = 40, 8, 2
    X = rng.uniform(-2, 2, size=(N, Q))
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(N, 1))
    Z = X[:M].copy()
    k = GPy.kern.RBF(Q, lengthscale=1.0) + GPy.kern.White(Q, variance=1e-4)
    m_s = GPy.models.SparseGPRegression(X, Y, kernel=k.copy(), Z=Z.copy())
    m_l = GPy.models.SparseGPRegression(X, Y, kernel=k.copy(), Z=Z.copy())
    m_s.inference_method = GPy.inference.latent_function_inference.VarDTC(sparse_linalg="stable")
    m_l.inference_method = GPy.inference.latent_function_inference.VarDTC(sparse_linalg="lq")
    assert m_s.inference_method.sparse_linalg == "stable"
    assert m_l.inference_method.sparse_linalg == "lq"
    for m in (m_s, m_l):
        m.parameters_changed()  # assigning inference_method does not recompute the model
    assert m_l.log_likelihood() == pytest.approx(m_s.log_likelihood(), rel=1e-10, abs=1e-8)


def test_fitc_lq_matches_stable_ll():
    rng = np.random.default_rng(3)
    N, M, Q = 40, 8, 2
    X = rng.uniform(-2, 2, size=(N, Q))
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(N, 1))
    Z = X[:M].copy()
    k = GPy.kern.RBF(Q, lengthscale=1.0)
    m_s = GPy.models.SparseGPRegression(X, Y, kernel=k.copy(), Z=Z.copy())
    m_l = GPy.models.SparseGPRegression(X, Y, kernel=k.copy(), Z=Z.copy())
    m_s.inference_method = GPy.inference.latent_function_inference.FITC(sparse_linalg="stable")
    m_l.inference_method = GPy.inference.latent_function_inference.FITC(sparse_linalg="lq")
    vardtc_ll = m_s.log_likelihood()
    for m in (m_s, m_l):
        m.parameters_changed()  # assigning inference_method does not recompute the model
    assert m_s.log_likelihood() != vardtc_ll
    assert m_l.log_likelihood() == pytest.approx(m_s.log_likelihood(), rel=1e-10, abs=1e-8)
    np.testing.assert_allclose(m_l.gradient, m_s.gradient, rtol=1e-6, atol=1e-8)
    assert m_l.checkgrad()


def test_sparse_linalg_property_aliases():
    inf = GPy.inference.latent_function_inference.VarDTC()
    assert inf.sparse_linalg == "lq"
    inf.sparse_linalg = "chol"
    assert inf.sparse_linalg == "stable"
    inf.sparse_linalg = "LQ"
    assert inf.sparse_linalg == "lq"

    fitc = GPy.inference.latent_function_inference.FITC()
    assert fitc.sparse_linalg == "lq"
    fitc.sparse_linalg = "chol"
    assert fitc.sparse_linalg == "stable"
    fitc.sparse_linalg = "LQ"
    assert fitc.sparse_linalg == "lq"


def test_default_is_lq_everywhere_and_stable_stays_available():
    """CIP-0013 step 3 / CIP-001F: 1.20 defaults to lq; stable is the escape hatch."""
    import inspect

    from GPy.inference.latent_function_inference import var_dtc_ops

    lvi = GPy.inference.latent_function_inference
    assert lvi.VarDTC().sparse_linalg == "lq"
    assert lvi.FITC().sparse_linalg == "lq"
    assert lvi.EPDTC().sparse_linalg == "lq"
    for fn in (var_dtc_ops.condition, var_dtc_ops.condition_with_gradients):
        assert inspect.signature(fn).parameters["sparse_linalg"].default == "lq"
    assert lvi.VarDTC(sparse_linalg="stable").sparse_linalg == "stable"
    assert lvi.FITC(sparse_linalg="stable").sparse_linalg == "stable"


def _fitted_epdtc():
    rng = np.random.default_rng(11)
    X = rng.uniform(-2, 2, size=(30, 1))
    Y = (X > 0).astype(float)
    m = GPy.models.SparseGPClassification(X, Y, num_inducing=6)
    assert isinstance(m.inference_method, GPy.inference.latent_function_inference.EPDTC)
    m.log_likelihood()
    return m.inference_method


def test_dicts_without_sparse_linalg_load_as_stable():
    """Models saved before sparse_linalg existed were computed with the stable path."""
    lvi = GPy.inference.latent_function_inference
    vardtc = lvi.VarDTC().to_dict()
    del vardtc["sparse_linalg"]
    assert lvi.LatentFunctionInference.from_dict(vardtc).sparse_linalg == "stable"

    ep = _fitted_epdtc().to_dict()
    del ep["sparse_linalg"]
    assert lvi.LatentFunctionInference.from_dict(ep).sparse_linalg == "stable"


@pytest.mark.parametrize("mode", ["stable", "lq"])
def test_epdtc_dict_roundtrip_keeps_mode(mode):
    lvi = GPy.inference.latent_function_inference
    ep = _fitted_epdtc()
    ep.sparse_linalg = mode
    assert lvi.LatentFunctionInference.from_dict(ep.to_dict()).sparse_linalg == mode


def test_default_lq_matches_stable_on_default_models():
    rng = np.random.default_rng(7)
    X = rng.uniform(-3, 3, size=(60, 1))
    Y = np.sin(X) + 0.1 * rng.normal(size=(60, 1))
    m = GPy.models.SparseGPRegression(X, Y, num_inducing=10)
    assert m.inference_method.sparse_linalg == "lq"
    ll, grad = m.log_likelihood(), m.gradient.copy()
    m.inference_method.sparse_linalg = "stable"
    m.parameters_changed()
    assert m.log_likelihood() == pytest.approx(ll, rel=1e-9, abs=1e-8)
    np.testing.assert_allclose(m.gradient, grad, rtol=1e-6, atol=1e-8)


def test_vardtc_to_dict_and_pickle_roundtrip():
    import pickle

    inf = GPy.inference.latent_function_inference.VarDTC(limit=2, sparse_linalg="lq")
    d = inf.to_dict()
    assert d["sparse_linalg"] == "lq"
    assert d["limit"] == 2

    restored = pickle.loads(pickle.dumps(inf))
    assert restored.sparse_linalg == "lq"
    assert restored.limit == 2

    # Older pickles stored only ``limit``.
    legacy = GPy.inference.latent_function_inference.VarDTC()
    legacy.__setstate__(3)
    assert legacy.limit == 3
    assert legacy.sparse_linalg == "stable"


def test_vardtc_lq_uncertain_inputs_falls_back_to_stable(caplog):
    import logging

    rng = np.random.default_rng(4)
    N, M, Q = 30, 6, 2
    X = rng.uniform(-1, 1, size=(N, Q))
    Y = np.sin(X[:, :1]) + 0.05 * rng.normal(size=(N, 1))
    Z = X[:M].copy()
    X_var = 0.05 * rng.random(size=X.shape) + 1e-3
    k = GPy.kern.RBF(Q, lengthscale=1.0)
    m = GPy.models.SparseGPRegression(X, Y, kernel=k, Z=Z, X_variance=X_var)
    inf = GPy.inference.latent_function_inference.VarDTC(sparse_linalg="lq")
    with caplog.at_level(logging.INFO, logger="vardtc"):
        _post, log_marginal, _grad = inf.inference(m.kern, m.X, m.Z, m.likelihood, m.Y)
    assert np.isfinite(np.asarray(log_marginal)).all()
    assert any("uncertain inputs" in r.getMessage() for r in caplog.records)
