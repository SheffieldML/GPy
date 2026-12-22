"""Load committed saved-model fixtures under the candidate (CIP-001D / REQ-0002)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest

import GPy

from release_validation.compare import close

pytestmark = pytest.mark.release

FIXTURES = Path(__file__).resolve().parent / "fixtures"
VERSIONS = ("1.13.2", "1.14.2", "1.15.0", "1.16.1")

# Historical pickles that load but cannot match golden predictions (CIP-001D ledger).
# EPDTC used VarDTC.__getstate__, which dropped EP site state; unpickle re-runs EP.
KNOWN_PICKLE_PRED_DRIFT = {
    ("1.13.2", "SparseGPClassification"): ("historical EPDTC pickle omits EP sites; predict re-runs EP"),
    ("1.14.2", "SparseGPClassification"): ("historical EPDTC pickle omits EP sites; predict re-runs EP"),
    ("1.15.0", "SparseGPClassification"): ("historical EPDTC pickle omits EP sites; predict re-runs EP"),
}


# JSON round-trips that already fail under the release that wrote the file, and equally under
# 1.16.1 and main (checked 2026-12-22): not 1.20 regressions, so strict xfails (they fail the
# suite if someone fixes them, prompting removal from this list).
KNOWN_JSON_LIMITATIONS = {
    "GPHeteroscedasticRegression": (
        ("1.13.2", "1.14.2", "1.15.0", "1.16.1"),
        "heteroscedastic likelihood reloads with the training-set noise shape and cannot predict at new inputs",
    ),
    "WarpedGP": (
        ("1.13.2", "1.14.2"),
        "WarpedGP JSON written by 1.13/1.14 reloads with different predictions (max |dmu| 0.156)",
    ),
}


def _json_cases():
    for version, name in _cases():
        known = KNOWN_JSON_LIMITATIONS.get(name)
        marks = []
        if known and version in known[0]:
            marks.append(pytest.mark.xfail(strict=True, reason=known[1]))
        yield pytest.param(version, name, marks=marks, id=f"{version}-{name}")


def _versions_with_fixtures() -> list[str]:
    return [v for v in VERSIONS if (FIXTURES / v / "META.json").is_file()]


def _model_names(version: str) -> list[str]:
    root = FIXTURES / version
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "predictions.json").is_file())


def _cases() -> list[tuple[str, str]]:
    cases = []
    for version in VERSIONS:
        for name in _model_names(version):
            cases.append((version, name))
    return cases


@pytest.fixture(scope="module")
def fixture_versions() -> list[str]:
    found = _versions_with_fixtures()
    if not found:
        pytest.skip(
            "No persistence fixtures yet; generate with "
            "release_validation/persistence/make_fixtures.py under each baseline"
        )
    return found


@pytest.mark.parametrize("version", VERSIONS)
def test_fixtures_present_or_documented(version: str, fixture_versions: list[str]):
    if version not in fixture_versions:
        pytest.skip(f"fixtures for {version} not generated yet")
    assert (FIXTURES / version / "META.json").is_file()
    assert _model_names(version), f"no model dirs under fixtures/{version}"


@pytest.mark.parametrize(("version", "name"), _cases() or [("1.15.0", "GPRegression")])
def test_pickle_and_predictions(version: str, name: str, fixture_versions: list[str]):
    if version not in fixture_versions:
        pytest.skip(f"fixtures for {version} not generated yet")
    if not _cases():
        pytest.skip("no fixture model cases")

    model_dir = FIXTURES / version / name
    expected = json.loads((model_dir / "predictions.json").read_text())
    if "error" in expected:
        pytest.xfail(f"{name}: fixture predict failed: {expected['error']}")

    pkl = model_dir / "model.pkl"
    if not pkl.is_file():
        pytest.skip(f"no pickle for {name}")
    try:
        with open(pkl, "rb") as f:
            model = pickle.load(f)
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"{version}/{name}: pickle load failed: {exc}")

    drift = KNOWN_PICKLE_PRED_DRIFT.get((version, name))
    if drift:
        pytest.xfail(drift)

    _assert_predictions(model, name, expected)


def _predict(model, name: str):
    Xtest = np.array([[0.0], [0.5], [1.0]])
    if name == "GPCoregionalizedRegression":
        Xt = np.hstack([Xtest, np.ones((3, 1))])
        return model.predict(Xt, Y_metadata={"output_index": np.ones((3, 1), dtype=int)})
    if name == "GPHeteroscedasticRegression":
        return model.predict(Xtest, Y_metadata={"output_index": np.zeros((3, 1), dtype=int)})
    if name == "BayesianGPLVM":
        return model.predict(model.X.mean.values[:3])
    return model.predict(Xtest)


def _assert_predictions(model, name: str, expected: dict) -> None:
    mu, var = _predict(model, name)
    got_mu = np.asarray(mu, dtype=float).ravel()[:6].tolist()
    got_var = np.asarray(var, dtype=float).ravel()[:6].tolist()
    assert close(got_mu, expected["mu"], fitted=False), (name, got_mu, expected["mu"])
    assert close(got_var, expected["var"], fitted=False), (name, got_var, expected["var"])


@pytest.mark.parametrize(("version", "name"), _cases() or [("1.15.0", "GPRegression")])
def test_gpy_load_of_pickle(version: str, name: str, fixture_versions: list[str]):
    """``GPy.load`` is the supported entry point for legacy pickles and must stay silent."""
    import warnings

    if version not in fixture_versions or not _cases():
        pytest.skip(f"fixtures for {version} not generated yet")
    model_dir = FIXTURES / version / name
    expected = json.loads((model_dir / "predictions.json").read_text())
    if "error" in expected:
        pytest.xfail(f"{name}: fixture predict failed: {expected['error']}")
    pkl = model_dir / "model.pkl"
    if not pkl.is_file():
        pytest.skip(f"no pickle for {name}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = GPy.load(str(pkl))
    assert not [w for w in caught if "paramz" in str(w.message)], [str(w.message) for w in caught]
    drift = KNOWN_PICKLE_PRED_DRIFT.get((version, name))
    if drift:
        pytest.xfail(drift)
    _assert_predictions(model, name, expected)


def _json_payload(model_dir: Path):
    for fname in ("to_dict.json", "model.json.json"):
        f = model_dir / fname
        if f.is_file():
            return json.loads(f.read_text())
    return None


@pytest.mark.parametrize(("version", "name"), list(_json_cases()) or [("1.15.0", "GPRegression")])
def test_json_roundtrip_loads_on_candidate(version: str, name: str, fixture_versions: list[str]):
    """``to_dict`` / ``save_model`` output from an older release loads and predicts."""
    if version not in fixture_versions or not _cases():
        pytest.skip(f"fixtures for {version} not generated yet")
    model_dir = FIXTURES / version / name
    expected = json.loads((model_dir / "predictions.json").read_text())
    if "error" in expected:
        pytest.xfail(f"{name}: fixture predict failed: {expected['error']}")
    if (model_dir / "to_dict_error.txt").is_file() or (model_dir / "save_model_error.txt").is_file():
        pytest.skip(f"{version} could not serialise {name} to JSON")
    payload = _json_payload(model_dir)
    if payload is None:
        pytest.skip(f"no JSON fixture for {name}")
    model = GPy.core.model.Model.from_dict(payload)
    _assert_predictions(model, name, expected)


def test_gpy_import_smoke():
    assert GPy.__version__
