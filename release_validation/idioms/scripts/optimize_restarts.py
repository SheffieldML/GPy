# ruff: noqa: TID251
"""Idiom `optimize_restarts` — CIP-001D usage pattern.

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
    m.optimize_restarts(num_restarts=3, verbose=False)
    return {"ll": round(float(m.log_likelihood()), 5)}


if __name__ == "__main__":
    main(run)
