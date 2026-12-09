# ruff: noqa: TID251
"""Idiom `coregionalized` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X1, Y1 = data(20)
    X2, Y2 = data(15)
    k = GPy.util.multioutput.ICM(input_dim=1, num_outputs=2, kernel=GPy.kern.RBF(1))
    m = GPy.models.GPCoregionalizedRegression([X1, X2], [Y1, Y2 + 1], kernel=k)
    m.optimize()
    Xn = np.array([[0.3, 1.0]])
    mu, var = m.predict(Xn, Y_metadata={"output_index": np.array([[1]])})
    return {"ll": float(m.log_likelihood()), "mu": r(mu)}


if __name__ == "__main__":
    main(run)
