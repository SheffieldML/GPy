# ruff: noqa: TID251
"""Idiom `kernel_algebra_and_active_dims` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X, Y = data(30, 3)
    k = (
        GPy.kern.RBF(2, active_dims=[0, 1], ARD=True) * GPy.kern.Linear(1, active_dims=[2])
        + GPy.kern.Bias(3)
        + GPy.kern.White(3)
    )
    m = GPy.models.GPRegression(X, Y, k)
    m.optimize()
    return {"ll": float(m.log_likelihood()), "n": int(m.size)}


if __name__ == "__main__":
    main(run)
