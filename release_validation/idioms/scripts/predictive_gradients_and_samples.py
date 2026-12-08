# ruff: noqa: TID251
"""Idiom `predictive_gradients_and_samples` — CIP-001D usage pattern.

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
    m.optimize()
    dmu, dv = m.predictive_gradients(np.array([[0.3], [1.2]]))
    s = m.posterior_samples_f(np.array([[0.3], [1.2]]), size=3)
    q = m.predict_quantiles(np.array([[0.3]]))
    return {"dmu": r(dmu), "dv": r(dv), "s_shape": list(s.shape), "q": r(np.hstack(q))}


if __name__ == "__main__":
    main(run)
