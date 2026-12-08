# ruff: noqa: TID251
"""Idiom `warped_gp` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X, Y = data()
    m = GPy.models.WarpedGP(X, np.exp(Y))
    m.optimize(max_iters=50)
    return {"ll": round(float(m.log_likelihood()), 4)}


if __name__ == "__main__":
    main(run)
