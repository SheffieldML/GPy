"""Unit tests for CIP-001D compare labels and tolerance tiers."""

from __future__ import annotations

import math

import pytest

from release_validation.compare import (
    BOTH_RAISE,
    CHANGED,
    FIXED,
    FIXED_RTOL,
    FITTED_RTOL,
    REGRESSION,
    SAME,
    classify,
    close,
    compare_maps,
    compare_pair,
    is_failure,
)

pytestmark = pytest.mark.release


def test_close_fixed_vs_fitted_tiers():
    assert close(1.0, 1.0 + 1e-11, fitted=False)
    assert not close(1.0, 1.0 + 1e-8, fitted=False)
    assert close(1.0, 1.0 + 1e-5, fitted=True)
    assert not close(1.0, 1.0 + 1e-3, fitted=True)
    assert close(float("nan"), float("nan"), fitted=False)
    assert FIXED_RTOL < FITTED_RTOL


@pytest.mark.parametrize(
    "a_ok,b_ok,same_res,expected",
    [
        (True, False, True, REGRESSION),
        (False, True, True, FIXED),
        (False, False, True, BOTH_RAISE),
        (True, True, True, SAME),
        (True, True, False, CHANGED),
    ],
)
def test_classify_status(a_ok, b_ok, same_res, expected):
    base = {"ok": a_ok, "res": {"x": 1.0}, "warnings": []}
    cand = {"ok": b_ok, "res": {"x": 1.0 if same_res else 2.0}, "warnings": []}
    if not a_ok:
        base = {"ok": False, "err": "E", "warnings": []}
    if not b_ok:
        cand = {"ok": False, "err": "E", "warnings": []}
    assert classify(base, cand, fitted=False) == expected


def test_compare_pair_new_warnings():
    base = {
        "name": "t",
        "fitted": False,
        "result": {"ok": True, "res": {"x": 1.0}, "warnings": []},
    }
    cand = {
        "name": "t",
        "fitted": False,
        "result": {
            "ok": True,
            "res": {"x": 1.0},
            "warnings": ["FutureWarning: example"],
        },
    }
    row = compare_pair("t", base, cand)
    assert row["status"] == SAME
    assert row["new_warnings"] == ["FutureWarning: example"]
    assert not is_failure(row)
    assert is_failure(row, warnings_as_errors=True)


def test_compare_maps_counts_regressions():
    baseline = {
        "a": {"name": "a", "fitted": False, "result": {"ok": True, "res": 1.0, "warnings": []}},
        "b": {"name": "b", "fitted": False, "result": {"ok": True, "res": 1.0, "warnings": []}},
    }
    candidate = {
        "a": {"name": "a", "fitted": False, "result": {"ok": False, "err": "boom", "warnings": []}},
        "b": {"name": "b", "fitted": False, "result": {"ok": True, "res": 1.0, "warnings": []}},
    }
    rows, bad = compare_maps(baseline, candidate)
    assert bad == 1
    assert rows[0]["status"] == REGRESSION
