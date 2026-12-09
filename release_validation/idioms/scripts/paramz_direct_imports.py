# ruff: noqa: TID251
"""Idiom `paramz_direct_imports` — CIP-001D usage pattern.

Tolerance tier: fixed.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = False


def run():
    import paramz
    from paramz import Param, Parameterized  # noqa: F401
    from paramz.transformations import Logexp  # noqa: F401

    p = GPy.core.Param("a", 1.0)
    return {"same_param_class": isinstance(p, paramz.Param)}


if __name__ == "__main__":
    main(run)
