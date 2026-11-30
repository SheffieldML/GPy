"""Pure NumPy Gaussian likelihood primitives (CIP-000F Stage 2).

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.
"""

from __future__ import annotations

import numpy as np

from ..util.backend import NUMPY, Backend, as_f64, as_scalar

log_2_pi = np.log(2.0 * np.pi)


def logpdf_link(link_f, y, variance, backend: Backend = NUMPY):
    """Independent Gaussian log density of ``y`` given mean ``link_f``."""
    xp = backend.xp
    link_f = as_f64(backend, link_f)
    y = as_f64(backend, y)
    variance = as_scalar(backend, variance)
    return -(1.0 / (2.0 * variance)) * ((y - link_f) ** 2) - 0.5 * xp.log(variance) - 0.5 * log_2_pi


def dlogpdf_dlink(link_f, y, variance, backend: Backend = NUMPY):
    """Gradient of ``logpdf_link`` wrt ``link_f``."""
    link_f = as_f64(backend, link_f)
    y = as_f64(backend, y)
    variance = as_scalar(backend, variance)
    s2_i = 1.0 / variance
    return s2_i * y - s2_i * link_f


def moments_match_ep(data, tau, v, variance, backend: Backend = NUMPY):
    """EP moments of the tilted distribution for one Gaussian observation.

    The cavity has precision ``tau`` and mean ``v / tau``. Returns ``(Z_hat, mu_hat, sigma2_hat)``:
    the normaliser, and the mean and variance of the tilted distribution.
    Shapes follow the inputs, as the class version did.
    """
    xp = backend.xp
    data = as_f64(backend, data)
    tau = as_f64(backend, tau)
    v = as_f64(backend, v)
    variance = as_f64(backend, variance)
    sigma2_hat = 1.0 / (1.0 / variance + tau)
    mu_hat = sigma2_hat * (data / variance + v)
    sum_var = variance + 1.0 / tau
    Z_hat = 1.0 / xp.sqrt(2.0 * xp.pi * sum_var) * xp.exp(-0.5 * (data - v / tau) ** 2.0 / sum_var)
    return Z_hat, mu_hat, sigma2_hat
