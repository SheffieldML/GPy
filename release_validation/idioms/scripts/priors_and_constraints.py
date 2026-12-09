# ruff: noqa: TID251
"""Idiom `priors_and_constraints` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m.kern.lengthscale.constrain_bounded(0.1, 5.0)
    m.kern.variance.set_prior(GPy.priors.LogGaussian(0, 1))
    m.Gaussian_noise.variance.fix(0.01)
    m.optimize()
    return {"params": r(m.param_array), "lp": float(m.log_prior())}


if __name__ == "__main__":
    main(run)
