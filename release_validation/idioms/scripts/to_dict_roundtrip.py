# ruff: noqa: TID251
"""Idiom `to_dict_roundtrip` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m.optimize()
    d = m.to_dict()
    m2 = GPy.models.GPRegression.from_dict(d)
    # Do not assert on key set: schema_version and friends may grow (CIP-0010).
    return {"ll": float(m2.log_likelihood()), "has_class": "class" in d}


if __name__ == "__main__":
    main(run)
