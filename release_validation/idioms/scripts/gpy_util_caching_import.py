# ruff: noqa: TID251
"""Idiom `gpy_util_caching_import` — CIP-001D usage pattern.

Tolerance tier: fixed.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = False


def run():
    from GPy.util.caching import Cache_this  # noqa: F401

    return {"ok": True}


if __name__ == "__main__":
    main(run)
