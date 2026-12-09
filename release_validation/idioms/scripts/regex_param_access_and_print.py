# ruff: noqa: TID251
"""Idiom `regex_param_access_and_print` — CIP-001D usage pattern.

Tolerance tier: fixed.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = False


def run():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m[".*lengthscale"] = 0.5
    m[".*variance"].constrain_positive()
    s = str(m)
    return {"len_str": len(s) > 0, "names": m.parameter_names()}


if __name__ == "__main__":
    main(run)
