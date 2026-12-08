# ruff: noqa: TID251
"""Idiom `hmc_full_priors` — CIP-001D usage pattern.

Tolerance tier: fixed.

Correct MCMC usage: a prior on every unfixed parameter so the sampling
target is a proper posterior (including under ``require_priors=True`` on main).
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, main

FITTED = False


def run():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    # Priors on kernel and likelihood noise — the pattern Emukit-style code missed.
    prior = GPy.priors.Gamma.from_EV(1.0, 10.0)
    m.kern.set_prior(prior)
    m.Gaussian_noise.variance.set_prior(prior)
    hmc = GPy.inference.mcmc.HMC(m, stepsize=0.05)
    s = hmc.sample(num_samples=20)
    return {"shape": list(s.shape)}


if __name__ == "__main__":
    main(run)
