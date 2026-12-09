# ruff: noqa: TID251
"""Idiom `hmc_mixed_priors` — CIP-001D usage pattern.

Tolerance tier: fixed.

Full coverage with different prior families on lengthscale, variance, and noise.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, main

FITTED = False


def run():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m.kern.variance.set_prior(GPy.priors.LogGaussian(0.0, 1.0))
    m.kern.lengthscale.set_prior(GPy.priors.Gamma.from_EV(1.0, 10.0))
    m.Gaussian_noise.variance.set_prior(GPy.priors.Gamma.from_EV(0.1, 1.0))
    hmc = GPy.inference.mcmc.HMC(m, stepsize=0.05)
    s = hmc.sample(num_samples=20)
    return {"shape": list(s.shape)}


if __name__ == "__main__":
    main(run)
