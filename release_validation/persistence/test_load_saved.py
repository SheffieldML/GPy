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
VERSIONS = ("1.13.2", "1.14.2", "1.15.0")

# Pickles that cannot reasonably load on the candidate (CIP-001D: record, don't silent-skip).
KNOWN_PICKLE_BREAKS = {
    ("1.13.2", "BayesianGPLVM"): "PSICOMP_RBF missing chunk_size on unpickle into current GPy",
    ("1.14.2", "BayesianGPLVM"): "PSICOMP_RBF missing chunk_size on unpickle into current GPy",
    ("1.15.0", "BayesianGPLVM"): "PSICOMP_RBF missing chunk_size on unpickle into current GPy",
    ("1.13.2", "GPClassification"): "pickle state is not a dictionary under current GPy",
    ("1.13.2", "SparseGPClassification"): "pickle int()/list mismatch under current GPy",
    ("1.14.2", "SparseGPClassification"): "EPDTC missing always_reset on unpickle into current GPy",
    ("1.15.0", "SparseGPClassification"): "EPDTC missing always_reset on unpickle into current GPy",
}


def _versions_with_fixtures() -> list[str]:
    return [v for v in VERSIONS if (FIXTURES / v / "META.json").is_file()]


def _model_names(version: str) -> list[str]:
    root = FIXTURES / version
    if not root.is_dir():
        return []
    return sorted(
        p.name for p in root.iterdir() if p.is_dir() and (p / "predictions.json").is_file()
    )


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

    reason = KNOWN_PICKLE_BREAKS.get((version, name))
    if reason:
        pytest.xfail(reason)

    pkl = model_dir / "model.pkl"
    if not pkl.is_file():
        pytest.skip(f"no pickle for {name}")
    try:
        with open(pkl, "rb") as f:
            model = pickle.load(f)
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"{version}/{name}: pickle load failed: {exc}")

    Xtest = np.array([[0.0], [0.5], [1.0]])
    if name == "GPCoregionalizedRegression":
        Xt = np.hstack([Xtest, np.ones((3, 1))])
        mu, var = model.predict(Xt, Y_metadata={"output_index": np.ones((3, 1), dtype=int)})
    elif name == "GPHeteroscedasticRegression":
        mu, var = model.predict(Xtest, Y_metadata={"output_index": np.zeros((3, 1), dtype=int)})
    elif name == "BayesianGPLVM":
        mu, var = model.predict(model.X.mean.values[:3])
    else:
        mu, var = model.predict(Xtest)

    got_mu = np.asarray(mu, dtype=float).ravel()[:6].tolist()
    got_var = np.asarray(var, dtype=float).ravel()[:6].tolist()
    assert close(got_mu, expected["mu"], fitted=False), (name, got_mu, expected["mu"])
    assert close(got_var, expected["var"], fitted=False), (name, got_var, expected["var"])


def test_gpy_import_smoke():
    assert GPy.__version__
