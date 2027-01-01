"""The paramz-layer inventory script is deterministic, follows its rules and is current (CIP-0017 Phase 0)."""

import importlib.util

from GPy.testing._checkout import REPO, needs_checkout

SCRIPT = REPO / "scripts" / "paramz_inventory.py"

pytestmark = needs_checkout

# Pinned so that a change to the public paramz-backed surface is reviewed, not silent.
EXPECTED_PUBLIC = {"ObsAr", "Param", "Parameterized", "Pickleable", "paramz", "paramz_load"}


def _load():
    spec = importlib.util.spec_from_file_location("paramz_inventory", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inventory_is_deterministic():
    inv = _load()
    assert inv.build() == inv.build()


def test_public_subset_matches_api_inventory():
    inv = _load()
    evidence = inv.public_symbols((inv.ROOT / "API_INVENTORY.txt").read_text(encoding="utf-8"))
    assert set(evidence) == EXPECTED_PUBLIC
    for symbol, (number, text) in evidence.items():
        if number:  # named in API_INVENTORY.txt, so the cited line really contains it
            assert symbol in text
        else:  # overrides must carry a reason
            assert inv.REACHABILITY_OVERRIDES[symbol]


def test_scanner_ignores_strings_and_comments_but_sees_uses():
    inv = _load()
    assert inv.find_uses("x = 'Param'  # add_observer here\n") == []
    uses = inv.find_uses("from paramz.core import index_operations\nclass A(Parameterized):\n    pass\n")
    symbols = {symbol for _line, symbol, _kind in uses}
    assert {"paramz", "Parameterized"} <= symbols


def test_categories_follow_the_rules():
    inv = _load()
    assert inv._category("GPy/testing/test_x.py") == "test"
    assert inv._category("GPy/core/parameterization/param.py") == "layer"
    assert inv._category("GPy/core/__init__.py") == "export"
    assert inv._category("GPy/core/gp.py") == "internal"


def test_check_reports_a_stale_snapshot(tmp_path, monkeypatch, capsys):
    inv = _load()
    snap = tmp_path / "PARAMZ_INVENTORY.txt"
    monkeypatch.setattr(inv, "SNAPSHOT", snap)
    snap.write_text(inv.build() + "stale\n", encoding="utf-8")
    assert inv.main(["--check"]) == 1
    assert "stale" in capsys.readouterr().out
    assert inv.main(["--write"]) == 0
    assert inv.main(["--check"]) == 0


def _small_repository(root, code):
    (root / "GPy").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "API_INVENTORY.txt").write_text("class GPy.Param(name)\n", encoding="utf-8")
    (root / "GPy" / "a.py").write_text(code, encoding="utf-8")
    return root


def test_snapshot_changes_with_uses_but_not_with_line_numbers(tmp_path):
    inv = _load()
    code = "x = Param('x')\n"
    base = _small_repository(tmp_path / "base", code)
    moved = _small_repository(tmp_path / "moved", "import os\n\n\n" + code)
    added = _small_repository(tmp_path / "added", code + "y = Param('y')\n")
    # An entry added to the API inventory above the one that is cited.
    (moved / "API_INVENTORY.txt").write_text("class GPy.Other\nclass GPy.Param(name)\n", encoding="utf-8")
    assert inv.build(moved) == inv.build(base)
    assert inv.build(added) != inv.build(base)
    assert inv.report(moved) != inv.report(base)


def test_checked_in_snapshot_is_current():
    inv = _load()
    assert inv.SNAPSHOT.exists(), "run: python scripts/paramz_inventory.py --write"
    assert inv.SNAPSHOT.read_text(encoding="utf-8") == inv.build(), "PARAMZ_INVENTORY.txt is stale; run --write"
