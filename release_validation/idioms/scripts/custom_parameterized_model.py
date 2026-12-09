# ruff: noqa: TID251
"""Idiom `custom_parameterized_model` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
    class Toy(GPy.core.Model):
        def __init__(self):
            super().__init__("toy")
            self.a = GPy.core.Param("a", 2.0)
            self.link_parameter(self.a)

        def log_likelihood(self):
            return -float(((self.a - 3.0) ** 2).item())

        def parameters_changed(self):
            self.a.gradient = -2 * (self.a - 3.0)

    t = Toy()
    t.optimize()
    return {"a": r(t.a)}


if __name__ == "__main__":
    main(run)
