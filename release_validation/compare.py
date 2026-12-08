#!/usr/bin/env python3
"""Compare idiom / persistence outputs: baseline vs candidate (CIP-001D).

Labels each case ``same``, ``CHANGED VALUES``, ``REGRESSION (now raises)``,
``FIXED (raised before)``, or ``both raise (pre-existing)``. Exit 1 on
regressions or out-of-tolerance value changes.

Tolerance tiers (CIP-001D):

- **fixed** (no ``optimize``): ``rtol=1e-10``, ``atol=1e-12``
- **fitted** (after ``optimize``): ``rtol=1e-4``, ``atol=1e-6``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SAME = "same"
CHANGED = "CHANGED VALUES"
REGRESSION = "REGRESSION (now raises)"
FIXED = "FIXED (raised before)"
BOTH_RAISE = "both raise (pre-existing)"
MISSING = "MISSING"

FIXED_RTOL, FIXED_ATOL = 1e-10, 1e-12
FITTED_RTOL, FITTED_ATOL = 1e-4, 1e-6


def close(x: Any, y: Any, *, fitted: bool) -> bool:
    rtol, atol = (FITTED_RTOL, FITTED_ATOL) if fitted else (FIXED_RTOL, FIXED_ATOL)
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        if math.isnan(x) and math.isnan(y):
            return True
        return math.isclose(float(x), float(y), rel_tol=rtol, abs_tol=atol)
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(close(i, j, fitted=fitted) for i, j in zip(x, y, strict=True))
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(close(x[k], y[k], fitted=fitted) for k in x)
    return x == y


def classify(base: dict | None, cand: dict | None, *, fitted: bool) -> str:
    if base is None or cand is None:
        return MISSING
    a_ok, b_ok = bool(base.get("ok")), bool(cand.get("ok"))
    if a_ok and not b_ok:
        return REGRESSION
    if not a_ok and b_ok:
        return FIXED
    if not a_ok:
        return BOTH_RAISE
    if close(base.get("res"), cand.get("res"), fitted=fitted):
        return SAME
    return CHANGED


def compare_pair(
    name: str,
    base_entry: dict,
    cand_entry: dict,
    *,
    fitted: bool | None = None,
) -> dict:
    """Compare one idiom. Entries are either full baseline files or result dicts."""
    if "result" in base_entry:
        fitted = bool(base_entry.get("fitted", False)) if fitted is None else fitted
        base_res = base_entry["result"]
        cand_res = cand_entry["result"] if "result" in cand_entry else cand_entry
    else:
        fitted = bool(fitted) if fitted is not None else False
        base_res, cand_res = base_entry, cand_entry

    status = classify(base_res, cand_res, fitted=fitted)
    new_warnings = sorted(set(cand_res.get("warnings", [])) - set(base_res.get("warnings", [])))
    return {
        "name": name,
        "status": status,
        "fitted": fitted,
        "new_warnings": new_warnings,
        "baseline": base_res,
        "candidate": cand_res,
    }


def is_failure(row: dict, *, warnings_as_errors: bool = False) -> bool:
    if row["status"] in {REGRESSION, CHANGED, MISSING}:
        return True
    if warnings_as_errors and row.get("new_warnings"):
        return True
    return False


def compare_maps(
    baseline: dict[str, dict],
    candidate: dict[str, dict],
    *,
    warnings_as_errors: bool = False,
) -> tuple[list[dict], int]:
    names = sorted(set(baseline) | set(candidate))
    rows = []
    bad = 0
    for name in names:
        b, c = baseline.get(name), candidate.get(name)
        if b is None or c is None:
            row = {
                "name": name,
                "status": MISSING,
                "fitted": bool((b or c or {}).get("fitted", False)),
                "new_warnings": [],
                "baseline": b,
                "candidate": c,
            }
        else:
            row = compare_pair(name, b, c)
        if is_failure(row, warnings_as_errors=warnings_as_errors):
            bad += 1
        rows.append(row)
    return rows, bad


def load_baseline_dir(path: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(path.glob("*.json")):
        data = json.loads(p.read_text())
        out[data.get("name", p.stem)] = data
    return out


def render_text(rows: list[dict], *, baseline_label: str, candidate_label: str) -> str:
    lines = [f"baseline {baseline_label}  vs  candidate {candidate_label}", ""]
    for row in rows:
        lines.append(f"{row['name']:38s} {row['status']}")
        if row["status"] in {REGRESSION, CHANGED, MISSING}:
            b = row.get("baseline")
            c = row.get("candidate")
            if isinstance(b, dict) and "result" in b:
                b = b["result"]
            if isinstance(c, dict) and "result" in c:
                c = c["result"]
            lines.append(f"    baseline : {(b or {}).get('res', (b or {}).get('err'))}")
            lines.append(f"    candidate: {(c or {}).get('res', (c or {}).get('err'))}")
        for w in row.get("new_warnings") or []:
            lines.append(f"    new warning: {w}")
    n_bad = sum(1 for r in rows if is_failure(r))
    lines.append("")
    lines.append(f"{n_bad} regression(s)")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path, help="Baseline JSON file or baselines/VERSION dir")
    p.add_argument("candidate", type=Path, help="Candidate JSON file (aggregate) or dir")
    p.add_argument("--warnings-as-errors", action="store_true")
    args = p.parse_args(argv)

    if args.baseline.is_dir():
        baseline = load_baseline_dir(args.baseline)
        baseline_label = args.baseline.name
    else:
        raw = json.loads(args.baseline.read_text())
        if "results" in raw:
            baseline = {
                k: {"name": k, "fitted": False, "result": v, "version": raw.get("version")}
                for k, v in raw["results"].items()
            }
            baseline_label = str(raw.get("version", args.baseline))
        else:
            baseline = {raw["name"]: raw}
            baseline_label = str(raw.get("version", args.baseline))

    if args.candidate.is_dir():
        candidate = load_baseline_dir(args.candidate)
        candidate_label = args.candidate.name
    else:
        raw = json.loads(args.candidate.read_text())
        if "results" in raw:
            candidate = {
                k: {"name": k, "fitted": False, "result": v, "version": raw.get("version")}
                for k, v in raw["results"].items()
            }
            candidate_label = str(raw.get("version", args.candidate))
        else:
            candidate = {raw["name"]: raw}
            candidate_label = str(raw.get("version", args.candidate))

    rows, bad = compare_maps(baseline, candidate, warnings_as_errors=args.warnings_as_errors)
    sys.stdout.write(render_text(rows, baseline_label=baseline_label, candidate_label=candidate_label))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
