"""CIP-0016 Phase 0: the ops-module audit script and its checked-in baseline."""

from __future__ import annotations

import importlib.util
import json
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ops_audit.py"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="scripts/ not present (installed package)")


@pytest.fixture(scope="module")
def audit_module():
    spec = importlib.util.spec_from_file_location("ops_audit", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ops_audit"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fake_repo(audit_module, tmp_path, monkeypatch):
    """Point the auditor at a throwaway tree so detection can be tested."""
    pkg = tmp_path / "GPy" / "kern" / "src"
    pkg.mkdir(parents=True)
    monkeypatch.setattr(audit_module, "ROOT", tmp_path)
    monkeypatch.setattr(audit_module, "EXTRA_OPS_MODULES", [])
    monkeypatch.setattr(audit_module, "BASELINE", tmp_path / "baseline.json")

    def write(source: str):
        (pkg / "toy_ops.py").write_text(textwrap.dedent(source))
        return audit_module.audit()

    return write


def _kinds(findings):
    return {(f["rule"], f["kind"]) for f in findings}


def test_checked_in_baseline_is_current(audit_module):
    """No new departures: the baseline matches the real ops modules."""
    assert audit_module.check(audit_module.audit()) == 0


def test_baseline_modules_are_the_ops_modules(audit_module):
    baseline = json.loads((REPO / "scripts" / "ops_audit_baseline.json").read_text())
    assert baseline["modules"] == [p.relative_to(REPO).as_posix() for p in audit_module.find_ops_modules()]
    assert "GPy/util/sparse_linalg.py" in baseline["modules"]


def test_no_framework_imports_in_real_ops_modules(audit_module):
    assert [f for f in audit_module.audit() if f["rule"] == "R2"] == []


def test_clean_function_has_no_findings(fake_repo):
    assert (
        fake_repo(
            """
            import numpy as np

            def f(x, y):
                z = x * y
                return np.exp(-z)
            """
        )
        == []
    )


def test_detects_mutation(fake_repo):
    found = _kinds(
        fake_repo(
            """
            import numpy as np

            def f(x, out_arr):
                x[0] = 1.0
                np.fill_diagonal(x, 0.0)
                np.add(x, 1.0, out=out_arr)
                x += 1
                return x
            """
        )
    )
    assert ("R1", "subscript-assignment") in found
    assert ("R1", "inplace-call:fill_diagonal") in found
    assert ("R1", "out-argument") in found
    assert ("R1", "augassign-to-parameter") in found


def test_local_augassign_is_not_flagged(fake_repo):
    findings = fake_repo(
        """
        def f(x):
            total = 0.0
            total += x
            return total
        """
    )
    assert findings == []


def test_detects_framework_imports_absolute_and_relative(fake_repo):
    found = fake_repo(
        """
        from GPy.core.parameterization import Param
        from ...core.parameterization.caching import Cache_this
        import paramz
        """
    )
    assert [f["rule"] for f in found] == ["R2", "R2", "R2"]


def test_detects_randomness_precision_control_flow_and_state(fake_repo):
    found = _kinds(
        fake_repo(
            """
            import numpy as np

            def f(x):
                while True:
                    break
                if np.any(x < 0):
                    x = x.astype(np.float32)
                noise = np.random.randn(3)
                return {"x": x}
            """
        )
    )
    assert ("R3", "while-loop") in found
    assert ("R3", "branch-on-array-value") in found
    assert ("R4", "downcast") in found
    assert ("R5", "global-random") in found
    assert ("R7", "dict-return") in found


def test_check_fails_on_new_finding_and_passes_after_baseline(fake_repo, audit_module):
    clean = fake_repo("def f(x):\n    return x\n")
    audit_module.BASELINE.write_text(json.dumps(audit_module.to_baseline(clean)))
    assert audit_module.check(clean) == 0
    dirty = fake_repo("def f(x):\n    x[0] = 1.0\n    return x\n")
    assert audit_module.check(dirty) == 1
    audit_module.BASELINE.write_text(json.dumps(audit_module.to_baseline(dirty)))
    assert audit_module.check(dirty) == 0


def test_framework_import_always_fails_even_if_baselined(fake_repo, audit_module):
    dirty = fake_repo("from GPy.core.parameterization import Param\n")
    audit_module.BASELINE.write_text(json.dumps(audit_module.to_baseline(dirty)))
    assert audit_module.check(dirty) == 1
