# ruff: noqa: TID251
"""Idiom `inplace_X_mutation_cache` — CIP-001D usage pattern.

Tolerance tier: fixed.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = False


def run():
    # Pattern from BO loops: mutate model.X in place, or set_XY, then predict. Stale caches would show here.
    X, Y = data()
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))
    ll0 = float(m.log_likelihood())
    m.set_XY(X[:20], Y[:20])
    ll1 = float(m.log_likelihood())
    m.set_XY(X, Y)
    ll2 = float(m.log_likelihood())
    return {"ll0": ll0, "ll_sub": ll1, "ll_back": ll2}


if __name__ == "__main__":
    main(run)
