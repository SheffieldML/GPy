"""CIP-0010 Workstreams C & D: first-pass golden-value corpus and versioned JSON round-trips.

This module serves two roles:
1. Regression tests in GPy 1 (numerical refactors must stay within the recorded
   tolerances for both fixed-parameter value parity and post-optimisation parity).
2. Parity and migration contract for a future GPy2 (every first-pass model
   round-trips cleanly through versioned ``to_dict`` / ``from_dict`` JSON).

To regenerate the checked-in fixtures under ``GPy/testing/fixtures/golden_corpus/``::

    python scripts/generate_golden_corpus.py
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

import GPy

CORPUS_DIR = pathlib.Path(__file__).parent / "fixtures" / "golden_corpus"

_STRICT_VALUE_TOLS = {
    "log_likelihood": {"rtol": 1e-7, "atol": 1e-7},
    "gradient": {"rtol": 1e-6, "atol": 1e-6},
    "predict_mean": {"rtol": 1e-7, "atol": 1e-7},
    "predict_var": {"rtol": 1e-7, "atol": 1e-7},
    "predict_quantiles": {"rtol": 1e-6, "atol": 1e-6},
}

_EP_VALUE_TOLS = {
    "log_likelihood": {"rtol": 1e-5, "atol": 1e-5},
    "gradient": {"rtol": 1e-4, "atol": 1e-4},
    "predict_mean": {"rtol": 1e-5, "atol": 1e-5},
    "predict_var": {"rtol": 1e-5, "atol": 1e-5},
    "predict_noiseless": {"rtol": 1e-5, "atol": 1e-5},
}

_OPT_TOLS = {
    "log_likelihood": {"rtol": 1e-3, "atol": 1e-3},
    "predict_mean": {"rtol": 2e-2, "atol": 2e-2},
    "predict_var": {"rtol": 2e-2, "atol": 2e-2},
}

CORPUS_SPECS = [
    {
        "name": "gp_rbf",
        "description": "Exact GPRegression with isotropic RBF kernel (2D inputs)",
        "max_iters": 100,
        "has_quantiles": True,
        "check_opt_predictions": True,
        "tolerances": {"value_parity": _STRICT_VALUE_TOLS, "optimise_parity": _OPT_TOLS},
        "notes": "Platform BLAS differences may shift L-BFGS-B steps slightly while preserving log-likelihood.",
    },
    {
        "name": "gp_rbf_ard",
        "description": "Exact GPRegression with ARD RBF kernel (3D inputs)",
        "max_iters": 100,
        "has_quantiles": True,
        "check_opt_predictions": True,
        "tolerances": {"value_parity": _STRICT_VALUE_TOLS, "optimise_parity": _OPT_TOLS},
        "notes": "ARD lengthscales over 3 dimensions; one dimension is weakly relevant.",
    },
    {
        "name": "gp_matern32",
        "description": "Exact GPRegression with Matern32 kernel (2D inputs)",
        "max_iters": 100,
        "has_quantiles": True,
        "check_opt_predictions": True,
        "tolerances": {"value_parity": _STRICT_VALUE_TOLS, "optimise_parity": _OPT_TOLS},
        "notes": "Canonical non-infinitely-differentiable stationary kernel.",
    },
    {
        "name": "gp_sum_prod",
        "description": "Exact GPRegression with composite kernel RBF + Matern32 * Linear (2D inputs)",
        "max_iters": 100,
        "has_quantiles": True,
        "check_opt_predictions": True,
        "tolerances": {"value_parity": _STRICT_VALUE_TOLS, "optimise_parity": _OPT_TOLS},
        "notes": "Exercises Add and Prod kernel composition, gradients, and nested to_dict serialization.",
    },
    {
        "name": "sparse_gp_rbf",
        "description": "SparseGPRegression (VarDTC) with RBF kernel and fixed inducing points",
        "max_iters": 100,
        "has_quantiles": True,
        "check_opt_predictions": True,
        "tolerances": {"value_parity": _STRICT_VALUE_TOLS, "optimise_parity": _OPT_TOLS},
        "notes": "Variational inducing-point regression (VarDTC).",
    },
    {
        "name": "gp_classification_ep",
        "description": "GPClassification with RBF kernel, Bernoulli likelihood, and EP inference",
        "max_iters": 100,
        "has_quantiles": False,
        "check_opt_predictions": True,
        "tolerances": {"value_parity": _EP_VALUE_TOLS, "optimise_parity": _OPT_TOLS},
        "notes": "EP is iterative; tolerances allow minor cross-BLAS fixed-point differences.",
    },
    {
        "name": "gplvm_rbf",
        "description": "GPLVM with 2D latent space and RBF(ARD) + Bias kernel",
        "max_iters": 60,
        "has_quantiles": True,
        "check_opt_predictions": False,
        "tolerances": {"value_parity": _STRICT_VALUE_TOLS, "optimise_parity": _OPT_TOLS},
        "notes": "Optimised latent X is only identifiable up to orthogonal rotation/reflection, so optimise parity checks log-likelihood.",
    },
]

_SPEC_BY_NAME = {spec["name"]: spec for spec in CORPUS_SPECS}


def generate_case_inputs(name: str) -> dict[str, np.ndarray]:
    """Deterministically generate fixed datasets for a corpus case."""
    if name == "gp_rbf":
        rng = np.random.default_rng(1001)
        X = rng.uniform(-2.0, 2.0, size=(24, 2))
        Y = np.sin(X[:, :1]) + 0.5 * np.cos(X[:, 1:2]) + 0.1 * rng.normal(size=(24, 1))
        X_test = rng.uniform(-2.2, 2.2, size=(10, 2))
        return {"X": X, "Y": Y, "X_test": X_test}

    if name == "gp_rbf_ard":
        rng = np.random.default_rng(1002)
        X = rng.uniform(-2.0, 2.0, size=(28, 3))
        Y = np.sin(1.2 * X[:, :1]) + 0.4 * X[:, 1:2] + 0.05 * X[:, 2:3] + 0.1 * rng.normal(size=(28, 1))
        X_test = rng.uniform(-2.2, 2.2, size=(10, 3))
        return {"X": X, "Y": Y, "X_test": X_test}

    if name == "gp_matern32":
        rng = np.random.default_rng(1003)
        X = rng.uniform(-2.0, 2.0, size=(24, 2))
        Y = np.cos(1.3 * X[:, :1]) * np.exp(-0.2 * X[:, 1:2] ** 2) + 0.1 * rng.normal(size=(24, 1))
        X_test = rng.uniform(-2.2, 2.2, size=(10, 2))
        return {"X": X, "Y": Y, "X_test": X_test}

    if name == "gp_sum_prod":
        rng = np.random.default_rng(1004)
        X = rng.uniform(-2.0, 2.0, size=(26, 2))
        Y = 0.6 * X[:, :1] + np.sin(X[:, 1:2]) + 0.3 * X[:, :1] * np.cos(X[:, 1:2]) + 0.1 * rng.normal(size=(26, 1))
        X_test = rng.uniform(-2.2, 2.2, size=(10, 2))
        return {"X": X, "Y": Y, "X_test": X_test}

    if name == "sparse_gp_rbf":
        rng = np.random.default_rng(1005)
        X = rng.uniform(-2.5, 2.5, size=(40, 2))
        Y = np.sin(X[:, :1]) + 0.4 * np.cos(1.5 * X[:, 1:2]) + 0.15 * rng.normal(size=(40, 1))
        Z = rng.uniform(-2.2, 2.2, size=(10, 2))
        X_test = rng.uniform(-2.5, 2.5, size=(10, 2))
        return {"X": X, "Y": Y, "Z": Z, "X_test": X_test}

    if name == "gp_classification_ep":
        rng = np.random.default_rng(1006)
        X = rng.uniform(-2.0, 2.0, size=(24, 2))
        f_true = 1.5 * np.sin(X[:, :1]) - 0.8 * X[:, 1:2]
        Y = (f_true + 0.25 * rng.normal(size=(24, 1)) > 0.0).astype(np.float64)
        X_test = rng.uniform(-2.0, 2.0, size=(10, 2))
        return {"X": X, "Y": Y, "X_test": X_test}

    if name == "gplvm_rbf":
        rng = np.random.default_rng(1007)
        t = np.linspace(0.0, 2.0 * np.pi, 18, endpoint=False)[:, None]
        latent_true = np.hstack([np.cos(t), np.sin(t)])
        W = rng.normal(scale=0.8, size=(2, 5))
        Y = latent_true @ W + 0.1 * rng.normal(size=(18, 5))
        X_init = latent_true + 0.15 * rng.normal(size=(18, 2))
        X_test = rng.uniform(-1.2, 1.2, size=(8, 2))
        return {"X_init": X_init, "Y": Y, "X_test": X_test}

    raise KeyError(f"Unknown golden corpus case: {name}")


def build_case_model(name: str, inputs: dict[str, np.ndarray]):
    """Construct the canonical model at fixed non-default initial parameters."""
    if name == "gp_rbf":
        k = GPy.kern.RBF(2, variance=1.3, lengthscale=0.85)
        return GPy.models.GPRegression(inputs["X"], inputs["Y"], kernel=k, noise_var=0.25)

    if name == "gp_rbf_ard":
        k = GPy.kern.RBF(3, variance=1.4, lengthscale=np.array([0.7, 1.3, 2.1]), ARD=True)
        return GPy.models.GPRegression(inputs["X"], inputs["Y"], kernel=k, noise_var=0.2)

    if name == "gp_matern32":
        k = GPy.kern.Matern32(2, variance=1.2, lengthscale=0.9)
        return GPy.models.GPRegression(inputs["X"], inputs["Y"], kernel=k, noise_var=0.22)

    if name == "gp_sum_prod":
        k = GPy.kern.RBF(2, variance=0.9, lengthscale=1.1) + (
            GPy.kern.Matern32(2, variance=0.7, lengthscale=0.8) * GPy.kern.Linear(2, variances=0.6)
        )
        return GPy.models.GPRegression(inputs["X"], inputs["Y"], kernel=k, noise_var=0.18)

    if name == "sparse_gp_rbf":
        k = GPy.kern.RBF(2, variance=1.2, lengthscale=0.95)
        m = GPy.models.SparseGPRegression(inputs["X"], inputs["Y"], kernel=k, Z=inputs["Z"].copy())
        m.likelihood.variance = 0.25
        return m

    if name == "gp_classification_ep":
        k = GPy.kern.RBF(2, variance=1.5, lengthscale=1.1)
        ep = GPy.inference.latent_function_inference.EP(epsilon=1e-9, rng=np.random.default_rng(1006))
        return GPy.models.GPClassification(inputs["X"], inputs["Y"], kernel=k, inference_method=ep)

    if name == "gplvm_rbf":
        k = GPy.kern.RBF(2, variance=1.1, lengthscale=np.array([0.9, 1.2]), ARD=True) + GPy.kern.Bias(2, variance=0.15)
        m = GPy.models.GPLVM(inputs["Y"], input_dim=2, X=inputs["X_init"].copy(), kernel=k)
        m.likelihood.variance = 0.2
        return m

    raise KeyError(f"Unknown golden corpus case: {name}")


def _load_case(name: str) -> tuple[dict[str, np.ndarray], dict]:
    npz_path = CORPUS_DIR / f"{name}.npz"
    json_path = CORPUS_DIR / f"{name}.json"
    assert npz_path.exists(), f"Missing golden corpus data: {npz_path}"
    assert json_path.exists(), f"Missing golden corpus metadata: {json_path}"
    with np.load(npz_path) as data:
        arrays = {k: data[k] for k in data.files}
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    return arrays, meta


@pytest.mark.parametrize("name", [spec["name"] for spec in CORPUS_SPECS])
def test_golden_corpus_value_parity(name: str):
    """Fixed-parameter log-likelihood, gradient, and predictions match the golden oracle."""
    arrays, meta = _load_case(name)
    tols = meta["tolerances"]["value_parity"]
    m = build_case_model(name, arrays)

    np.testing.assert_allclose(m.param_array, arrays["fixed_param_array"], rtol=1e-12, atol=1e-12)

    ll = float(np.asarray(m.log_likelihood()).item())
    np.testing.assert_allclose(ll, float(arrays["fixed_log_likelihood"]), **tols["log_likelihood"])
    np.testing.assert_allclose(m.gradient, arrays["fixed_gradient"], **tols["gradient"])

    pred_mean, pred_var = m.predict(arrays["X_test"])
    np.testing.assert_allclose(pred_mean, arrays["fixed_pred_mean"], **tols["predict_mean"])
    np.testing.assert_allclose(pred_var, arrays["fixed_pred_var"], **tols["predict_var"])

    if meta["has_quantiles"]:
        q05, q95 = m.predict_quantiles(arrays["X_test"], quantiles=(5.0, 95.0))
        np.testing.assert_allclose(q05, arrays["fixed_pred_q05"], **tols["predict_quantiles"])
        np.testing.assert_allclose(q95, arrays["fixed_pred_q95"], **tols["predict_quantiles"])
    else:
        nl_mean, nl_var = m.predict_noiseless(arrays["X_test"])
        np.testing.assert_allclose(nl_mean, arrays["fixed_noiseless_mean"], **tols["predict_noiseless"])
        np.testing.assert_allclose(nl_var, arrays["fixed_noiseless_var"], **tols["predict_noiseless"])


@pytest.mark.parametrize("name", [spec["name"] for spec in CORPUS_SPECS])
def test_golden_corpus_optimise_parity(name: str):
    """Post-optimisation log-likelihood (and predictions where identifiable) match the oracle."""
    arrays, meta = _load_case(name)
    tols = meta["tolerances"]["optimise_parity"]
    m = build_case_model(name, arrays)

    m.optimize(optimizer="lbfgsb", max_iters=meta["max_iters"], messages=False)
    opt_ll = float(np.asarray(m.log_likelihood()).item())
    np.testing.assert_allclose(opt_ll, float(arrays["opt_log_likelihood"]), **tols["log_likelihood"])

    if meta["check_opt_predictions"]:
        opt_mean, opt_var = m.predict(arrays["X_test"])
        np.testing.assert_allclose(opt_mean, arrays["opt_pred_mean"], **tols["predict_mean"])
        np.testing.assert_allclose(opt_var, arrays["opt_pred_var"], **tols["predict_var"])


@pytest.mark.parametrize("name", [spec["name"] for spec in CORPUS_SPECS])
def test_golden_corpus_to_dict_from_dict_roundtrip(name: str):
    """Every first-pass corpus model round-trips through versioned JSON to_dict/from_dict."""
    arrays, _meta = _load_case(name)
    m = build_case_model(name, arrays)

    d = m.to_dict(save_data=True)
    assert d["schema_version"] == GPy.core.model.Model.SCHEMA_VERSION

    # Ensure strict JSON serializability.
    payload = json.dumps(d)
    reloaded_dict = json.loads(payload)
    m2 = GPy.core.model.Model.from_dict(reloaded_dict)

    assert type(m2) is type(m)
    np.testing.assert_allclose(m2.param_array, m.param_array, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m2.log_likelihood(), m.log_likelihood(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(m2.gradient, m.gradient, rtol=1e-9, atol=1e-9)

    mean1, var1 = m.predict(arrays["X_test"])
    mean2, var2 = m2.predict(arrays["X_test"])
    np.testing.assert_allclose(mean2, mean1, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(var2, var1, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("name", [spec["name"] for spec in CORPUS_SPECS])
def test_golden_corpus_save_model_load_model_roundtrip(name: str, tmp_path):
    """Every first-pass corpus model round-trips through save_model/load_model (JSON and zip)."""
    arrays, _meta = _load_case(name)
    m = build_case_model(name, arrays)

    base = str(tmp_path / name)
    m.save_model(base, compress=False, save_data=True)
    m_json = GPy.core.model.Model.load_model(base + ".json")
    assert type(m_json) is type(m)
    np.testing.assert_allclose(m_json.log_likelihood(), m.log_likelihood(), rtol=1e-10, atol=1e-10)

    m.save_model(base, compress=True, save_data=True)
    m_zip = GPy.core.model.Model.load_model(base + ".zip")
    assert type(m_zip) is type(m)
    np.testing.assert_allclose(m_zip.log_likelihood(), m.log_likelihood(), rtol=1e-10, atol=1e-10)


def test_model_dict_schema_version_contract():
    """Pre-versioned dicts remain loadable; invalid or future schema versions raise ValueError."""
    inputs = generate_case_inputs("gp_rbf")
    m = build_case_model("gp_rbf", inputs)
    d = m.to_dict(save_data=True)
    assert d["schema_version"] == 1

    # Backward compatibility: pre-versioned dict (no schema_version key) loads cleanly.
    legacy = dict(d)
    legacy.pop("schema_version")
    m_legacy = GPy.core.model.Model.from_dict(legacy)
    np.testing.assert_allclose(m_legacy.log_likelihood(), m.log_likelihood(), rtol=1e-12, atol=1e-12)

    for bad_version in (0, -1, 999, True, "1"):
        bad = dict(d)
        bad["schema_version"] = bad_version
        with pytest.raises(ValueError, match="schema_version"):
            GPy.core.model.Model.from_dict(bad)


def test_gplvm_to_dict_save_data_false_roundtrip():
    """GPLVM.to_dict(save_data=False) keeps latent X, omits Y, and reloads with supplied Y."""
    inputs = generate_case_inputs("gplvm_rbf")
    m = build_case_model("gplvm_rbf", inputs)
    d = m.to_dict(save_data=False)
    assert d["schema_version"] == GPy.core.model.Model.SCHEMA_VERSION
    assert d["Y"] is None
    assert d["X"] is not None

    with pytest.raises(ValueError, match="data"):
        GPy.core.model.Model.from_dict(d)

    m_from_y = GPy.core.model.Model.from_dict(d, data=inputs["Y"])
    assert type(m_from_y) is GPy.models.GPLVM
    np.testing.assert_allclose(m_from_y.log_likelihood(), m.log_likelihood(), rtol=1e-10, atol=1e-10)

    m_from_tuple = GPy.core.model.Model.from_dict(d, data=(inputs["X_init"], inputs["Y"]))
    np.testing.assert_allclose(m_from_tuple.log_likelihood(), m.log_likelihood(), rtol=1e-10, atol=1e-10)
