# ruff: noqa: TID251
"""Idiom `pickle_roundtrip` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import pickle

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m.optimize()
    m2 = pickle.loads(pickle.dumps(m))
    return {"ll": float(m2.log_likelihood()), "mu": r(m2.predict(np.array([[0.1]]))[0])}


if __name__ == "__main__":
    main(run)
