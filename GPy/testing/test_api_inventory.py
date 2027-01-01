"""The API inventory script is deterministic and covers the documented rule (CIP-0010)."""

import importlib.util

from GPy.testing._checkout import REPO, needs_checkout

SCRIPT = REPO / "scripts" / "api_inventory.py"

pytestmark = needs_checkout


def _load():
    spec = importlib.util.spec_from_file_location("api_inventory", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inventory_is_deterministic_and_covers_the_rule():
    inv = _load()
    first, second = inv.build(), inv.build()
    assert first == second
    assert "class GPy.kern.RBF(input_dim, variance=1.0, lengthscale=None" in first
    assert "param variance: +ve" in first  # parameter and constraint listing
    assert "class GPy.models.GPRegression(X, Y, kernel=None" in first
    assert "GPy.core.Model.optimize(self, optimizer=None" in first  # behavioural checklist
    assert "[GPy.inference.mcmc]" in first and "HMC" in first  # __all__ names
    assert "0x" not in first  # no memory addresses in default reprs
    assert "<missing>" not in first  # every checklist name exists


def test_check_reports_a_diff(tmp_path, monkeypatch, capsys):
    inv = _load()
    snap = tmp_path / "API_INVENTORY.txt"
    monkeypatch.setattr(inv, "SNAPSHOT", snap)
    snap.write_text(inv.build().replace("variance=1.0", "variance=2.0", 1))
    assert inv.main(["--check"]) == 1
    assert "variance" in capsys.readouterr().out
    assert inv.main(["--write"]) == 0
    assert inv.main(["--check"]) == 0
