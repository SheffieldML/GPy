"""Run each CIP-001D idiom and compare against committed baselines."""

from __future__ import annotations

import importlib
import json

import GPy
import pytest

from release_validation.compare import BOTH_RAISE, FIXED, SAME, compare_pair, is_failure
from release_validation.conftest import IDIOM_BASELINES, IDIOM_SCRIPTS

pytestmark = pytest.mark.release

_SKIP = {"_helpers", "__init__"}


def _idiom_names() -> list[str]:
    return sorted(
        p.stem
        for p in IDIOM_SCRIPTS.glob("*.py")
        if p.stem not in _SKIP and not p.stem.startswith("_")
    )


@pytest.mark.parametrize("name", _idiom_names())
def test_idiom_matches_baseline(name: str, rv_baseline_id: str, rv_warnings_as_errors: bool):
    baseline_path = IDIOM_BASELINES / rv_baseline_id / f"{name}.json"
    assert baseline_path.is_file(), f"missing baseline {baseline_path}"
    baseline = json.loads(baseline_path.read_text())

    mod = importlib.import_module(f"release_validation.idioms.scripts.{name}")
    from release_validation.idioms.scripts._helpers import run_idiom

    cand_result = run_idiom(mod.run)
    cand = {
        "name": name,
        "version": GPy.__version__,
        "fitted": bool(getattr(mod, "FITTED", baseline.get("fitted", False))),
        "result": cand_result,
    }
    row = compare_pair(name, baseline, cand)

    # New warnings (e.g. CIP-001B FutureWarning) are reported but do not fail
    # unless --rv-warnings-as-errors is set.
    if is_failure(row, warnings_as_errors=rv_warnings_as_errors):
        pytest.fail(
            f"{name}: {row['status']}\n"
            f"  baseline={baseline['result']}\n"
            f"  candidate={cand_result}\n"
            f"  new_warnings={row['new_warnings']}"
        )

    assert row["status"] in {SAME, BOTH_RAISE, FIXED}


def test_idiom_corpus_nonempty():
    assert len(_idiom_names()) >= 20
