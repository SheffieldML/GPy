# ruff: noqa: TID251
"""Idiom `basic_regression` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))
    m.optimize()
    mu, var = m.predict(np.array([[0.5], [1.0]]))
    return {"ll": float(m.log_likelihood()), "mu": r(mu), "var": r(var), "params": r(m.param_array)}


if __name__ == "__main__":
    main(run)
