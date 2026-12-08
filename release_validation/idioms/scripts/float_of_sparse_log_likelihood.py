# ruff: noqa: TID251
"""Idiom `float_of_sparse_log_likelihood` — CIP-001D usage pattern.

Tolerance tier: fixed.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = False


def run():
    # Very common idiom: float(m.log_likelihood()). Sparse models return a (1, 1) array,
    # which NumPy >= 2.5 refuses to convert. Records a pre-existing papercut, not a 1.16 regression.
    X, Y = data(50)
    m = GPy.models.SparseGPRegression(X, Y, num_inducing=5)
    return {"ll": float(m.log_likelihood())}


if __name__ == "__main__":
    main(run)
