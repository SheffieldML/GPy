"""The paramz-layer inventory script is deterministic, follows its rules and is current (CIP-0017 Phase 0)."""

import importlib.util
import pathlib

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "paramz_inventory.py"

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


def test_checked_in_snapshot_is_current():
    inv = _load()
    assert inv.SNAPSHOT.exists(), "run: python scripts/paramz_inventory.py --write"
    assert inv.SNAPSHOT.read_text(encoding="utf-8") == inv.build(), "PARAMZ_INVENTORY.txt is stale; run --write"
