# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
"""Explicit random-number-generator normalisation (CIP-0016 Phase 5)."""

from __future__ import annotations

import numpy as np


def as_rng(rng=None):
    """Normalise an optional random-number-generator argument.

    Parameters
    ----------
    rng : None, int, numpy.random.Generator, or numpy.random.RandomState
        - ``None``: returns the global ``numpy.random`` module so default
          behaviour (including callers using ``np.random.seed``) is unchanged.
        - ``numpy.random.Generator`` or ``numpy.random.RandomState``: returned
          unchanged.
        - ``int`` (or ``np.integer``, excluding ``bool``): returns
          ``np.random.default_rng(int(rng))``.

    Returns
    -------
    module, numpy.random.Generator, or numpy.random.RandomState
        An object exposing the shared NumPy sampling methods
        (``standard_normal``, ``normal``, ``uniform``, ``multivariate_normal``,
        ``gamma``, ``exponential``, ``poisson``, ``binomial``, ``choice``,
        ``permutation``).
    """
    if rng is None:
        return np.random
    if isinstance(rng, (np.random.Generator, np.random.RandomState)):
        return rng
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        return np.random.default_rng(int(rng))
    raise TypeError(
        "rng must be None, an int seed, a numpy.random.Generator, or a "
        f"numpy.random.RandomState; got {type(rng).__name__}"
    )
