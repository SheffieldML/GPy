"""Diff two JSON outputs of idioms.py (baseline vs candidate). Exit 1 on any regression."""

import json
import math
import sys


def close(x, y, rtol=1e-4, atol=1e-6):
    # Prototype uses one loose tolerance because most idioms optimise; the CIP suite splits
    # fixed-parameter checks (tight) from fitted checks (loose).
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        return math.isclose(x, y, rel_tol=rtol, abs_tol=atol)
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(close(i, j, rtol, atol) for i, j in zip(x, y, strict=False))
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(close(x[k], y[k], rtol, atol) for k in x)
    return x == y


def main(base_path, cand_path):
    with open(base_path) as f:
        base = json.load(f)
    with open(cand_path) as f:
        cand = json.load(f)
    print(f"baseline {base['version']}  vs  candidate {cand['version']}\n")
    bad = 0
    for name in sorted(set(base["results"]) | set(cand["results"])):
        a, b = base["results"].get(name), cand["results"].get(name)
        if a is None or b is None:
            print(f"{name:38s} MISSING on {'baseline' if a is None else 'candidate'}")
            continue
        if a["ok"] and not b["ok"]:
            status = "REGRESSION (now raises)"
            bad += 1
        elif not a["ok"] and b["ok"]:
            status = "FIXED (raised before)"
        elif not a["ok"]:
            status = "both raise (pre-existing)"
        elif close(a["res"], b["res"]):
            status = "same"
        else:
            status = "CHANGED VALUES"
            bad += 1
        print(f"{name:38s} {status}")
        if status.startswith(("REG", "CHANGED")):
            print(f"    baseline : {a.get('res', a.get('err'))}\n    candidate: {b.get('res', b.get('err'))}")
        new_w = sorted(set(b["warnings"]) - set(a["warnings"]))
        if new_w:
            print("    new warnings:", *new_w, sep="\n      ")
    print(f"\n{bad} regression(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
