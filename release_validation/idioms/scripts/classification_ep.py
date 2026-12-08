# ruff: noqa: TID251
"""Idiom `classification_ep` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X, _ = data(60)
    Y = (X > 0).astype(float)
    m = GPy.models.GPClassification(X, Y)
    m.optimize()
    return {"ll": float(m.log_likelihood()), "p": r(m.predict(np.array([[0.5], [-0.5]]))[0])}


if __name__ == "__main__":
    main(run)
