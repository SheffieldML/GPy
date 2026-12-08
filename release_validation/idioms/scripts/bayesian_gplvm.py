# ruff: noqa: TID251
"""Idiom `bayesian_gplvm` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    rng = np.random.RandomState(0)
    Y = rng.randn(40, 5)
    m = GPy.models.BayesianGPLVM(Y, 2, num_inducing=8)
    m.optimize(max_iters=50)
    return {"ll": round(float(np.squeeze(m.log_likelihood())), 4)}


if __name__ == "__main__":
    main(run)
