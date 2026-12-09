# ruff: noqa: TID251
"""Idiom `normalizer_and_mean_function` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X, Y = data()
    mf = GPy.mappings.Linear(1, 1)
    m = GPy.models.GPRegression(X, Y + 5, normalizer=True, mean_function=mf)
    m.optimize()
    return {"mu": r(m.predict(np.array([[0.3]]))[0])}


if __name__ == "__main__":
    main(run)
