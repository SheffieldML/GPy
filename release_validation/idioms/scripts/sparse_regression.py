# ruff: noqa: TID251
"""Idiom `sparse_regression` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X, Y = data(200)
    m = GPy.models.SparseGPRegression(X, Y, num_inducing=10)
    m.optimize()
    return {"ll": float(np.squeeze(m.log_likelihood())), "mu": r(m.predict(np.array([[0.3]]))[0])}


if __name__ == "__main__":
    main(run)
