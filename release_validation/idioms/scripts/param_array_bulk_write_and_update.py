# ruff: noqa: TID251
"""Idiom `param_array_bulk_write_and_update` — CIP-001D usage pattern.

Tolerance tier: fixed.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = False


def run():
    # README pattern: m[:] = saved ; also people write m.param_array[:] then m.update_model(True)/parameters_changed()
    X, Y = data()
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))
    m[:] = np.array([2.0, 0.7, 0.05])
    ll_a = float(m.log_likelihood())
    m.param_array[:] = np.array([1.0, 1.0, 1.0])
    m.parameters_changed()
    ll_b = float(m.log_likelihood())
    m.optimizer_array = np.log(np.array([2.0, 0.7, 0.05]))
    ll_c = float(m.log_likelihood())
    return {"ll_a": ll_a, "ll_b": ll_b, "ll_c": ll_c}


if __name__ == "__main__":
    main(run)
