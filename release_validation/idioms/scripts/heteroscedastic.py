# ruff: noqa: TID251
"""Idiom `heteroscedastic` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X, Y = data()
    m = GPy.models.GPHeteroscedasticRegression(X, Y, GPy.kern.RBF(1))
    m[".*het_Gauss.variance"] = 0.05
    m.het_Gauss.variance.fix()
    m.optimize()
    return {"ll": float(m.log_likelihood())}


if __name__ == "__main__":
    main(run)
