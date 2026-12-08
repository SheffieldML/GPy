# ruff: noqa: TID251
"""Shared helpers for CIP-001D usage-idiom scripts."""

from __future__ import annotations

import json
import traceback
import warnings

import numpy as np


def data(n=30, d=1):
    rng = np.random.RandomState(1)
    X = rng.uniform(-3, 3, (n, d))
    Y = np.sin(X).sum(1, keepdims=True) + 0.1 * rng.randn(n, 1)
    return X, Y


def r(x):
    return np.round(np.asarray(x, dtype=float).ravel()[:6], 6).tolist()


def run_idiom(fn):
    """Execute an idiom function; return result dict with ok/res|err/warnings."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            np.random.seed(0)
            res = fn()
            out = {"ok": True, "res": res}
        except Exception as e:
            out = {
                "ok": False,
                "err": f"{type(e).__name__}: {e}"[:300],
                "tb": traceback.format_exc()[-600:],
            }
        cats = sorted(
            {
                f"{x.category.__name__}: {str(x.message)[:120]}"
                for x in w
                if not issubclass(x.category, ImportWarning)
            }
        )
        out["warnings"] = cats
    return out


def main(run):
    import GPy

    name = run.__name__ if hasattr(run, "__name__") else "idiom"
    # Allow `def run():` naming while keeping idiom key from module
    result = run_idiom(run)
    print(json.dumps({"name": name, "version": GPy.__version__, "result": result}, default=str))
