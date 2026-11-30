# Copyright (c) 2012, 2013 Ricardo Andrade
# Copyright (c) 2015 James Hensman
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np
from scipy.special import ndtr as std_norm_cdf

from . import normal_cdf_ops

__all__ = [
    "std_norm_cdf",
    "std_norm_pdf",
    "inv_std_norm_cdf",
    "logPdfNormal",
    "cdfNormal",
    "logCdfNormal",
    "derivLogCdfNormal",
]

# define a standard normal pdf
_sqrt_2pi = np.sqrt(2 * np.pi)


def std_norm_pdf(x):
    x = np.clip(x, -1e150, 1e150)
    return np.exp(-np.square(x) / 2) / _sqrt_2pi


def inv_std_norm_cdf(x):
    """
    Inverse cumulative standard Gaussian distribution
    Based on Winitzki, S. (2008)
    """
    z = 2 * x - 1
    ln1z2 = np.log(1 - z**2)
    a = 8 * (np.pi - 3) / (3 * np.pi * (4 - np.pi))
    b = 2 / (np.pi * a) + ln1z2 / 2
    inv_erf = np.sign(z) * np.sqrt(np.sqrt(b**2 - ln1z2 / a) - b)
    return np.sqrt(2) * inv_erf


# The Cody-based functions below are the NumPy instances of ``GPy.util.normal_cdf_ops``
# (CIP-0016 Phase 4b). They are kept here, with their scalar-friendly names, for existing callers.


def logPdfNormal(z):
    """
    Robust implementations of log pdf of a standard normal.

     @see [[https://github.com/mseeger/apbsint/blob/master/src/eptools/potentials/SpecfunServices.h original implementation]]
     in C from Matthias Seeger.
    """
    return normal_cdf_ops.log_pdf_normal(z)


def cdfNormal(z):
    """
    Robust implementations of cdf of a standard normal.

     @see [[https://github.com/mseeger/apbsint/blob/master/src/eptools/potentials/SpecfunServices.h original implementation]]
     in C from Matthias Seeger.
    """
    return normal_cdf_ops.cdf_normal(np, z)


def logCdfNormal(z):
    """
    Robust implementations of log cdf of a standard normal.

     @see [[https://github.com/mseeger/apbsint/blob/master/src/eptools/potentials/SpecfunServices.h original implementation]]
     in C from Matthias Seeger.
    """
    return normal_cdf_ops.log_cdf_normal(np, z)


def derivLogCdfNormal(z):
    """
    Robust implementations of derivative of the log cdf of a standard normal.

    @see [[https://github.com/mseeger/apbsint/blob/master/src/eptools/potentials/SpecfunServices.h original implementation]]
    in C from Matthias Seeger.
    """
    return normal_cdf_ops.deriv_log_cdf_normal(np, z)
