# ruff: noqa: TID251
"""Idiom `param_assignment_then_predict` — CIP-001D usage pattern.

Tolerance tier: fixed.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = False


def run():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))
    m.kern.lengthscale = 0.3
    a = m.predict(np.array([[0.2]]))[0]
    m.kern.lengthscale[:] = 2.0
    b = m.predict(np.array([[0.2]]))[0]
    m.Gaussian_noise.variance = 0.5
    c = m.predict(np.array([[0.2]]))[1]
    return {"a": r(a), "b": r(b), "c": r(c)}


if __name__ == "__main__":
    main(run)
