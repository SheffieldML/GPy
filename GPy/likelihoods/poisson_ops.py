"""Pure Poisson likelihood primitives (CIP-0016 Phase 4b).

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.

``log_y_factorial`` is ``gammaln(y + 1)``, computed by the caller. The backend has no special
functions, and the counts ``y`` are data, not parameters, so the caller supplies it.

Numerical warnings (for example division by zero at ``link_f = 0``) are the class's concern:
the ops do not open NumPy-only ``errstate`` contexts, so they trace under JAX.
"""

from __future__ import annotations

from ..util.backend import NUMPY, Backend, as_f64


def logpdf_log_link(f, y, log_y_factorial, backend: Backend = NUMPY):
    """Poisson log density with the Log link, in latent space: ``-e^f + y f - log y!``."""
    xp = backend.xp
    f = as_f64(backend, f)
    y = as_f64(backend, y)
    log_y_factorial = as_f64(backend, log_y_factorial)
    return -xp.exp(f) + y * f - log_y_factorial


def dlogpdf_df_log(f, y, backend: Backend = NUMPY):
    """Gradient of ``logpdf_log_link`` wrt ``f``: ``y - e^f``."""
    xp = backend.xp
    f = as_f64(backend, f)
    y = as_f64(backend, y)
    return y - xp.exp(f)


def d2logpdf_df2_log(f, backend: Backend = NUMPY):
    """Second derivative wrt ``f`` with the Log link: ``-e^f``."""
    xp = backend.xp
    f = as_f64(backend, f)
    return -xp.exp(f)


def d3logpdf_df3_log(f, backend: Backend = NUMPY):
    """Third derivative wrt ``f`` with the Log link: ``-e^f``."""
    xp = backend.xp
    f = as_f64(backend, f)
    return -xp.exp(f)


def logpdf_link(link_f, y, log_y_factorial, backend: Backend = NUMPY):
    """Poisson log density given the rate ``link_f = lambda``.

    ``y log(lambda)`` is taken as zero where ``y = 0``, so ``0 * log(0)`` stays finite.
    """
    xp = backend.xp
    link_f = as_f64(backend, link_f)
    y = as_f64(backend, y)
    log_y_factorial = as_f64(backend, log_y_factorial)
    log_rate = xp.log(link_f)
    y_log_rate = xp.where(y == 0, 0.0, y * log_rate)
    return -link_f + y_log_rate - log_y_factorial


def dlogpdf_dlink(link_f, y, backend: Backend = NUMPY):
    """Gradient of ``logpdf_link`` wrt the rate: ``y / lambda - 1``, with ``-1`` at ``y = lambda = 0``."""
    xp = backend.xp
    link_f = as_f64(backend, link_f)
    y = as_f64(backend, y)
    grad = y / link_f - 1.0
    return xp.where((y == 0) & (link_f == 0), -1.0, grad)


def d2logpdf_dlink2(link_f, y, backend: Backend = NUMPY):
    """Second derivative wrt the rate: ``-y / lambda**2`` (diagonal; the likelihood factorises)."""
    link_f = as_f64(backend, link_f)
    y = as_f64(backend, y)
    return -y / (link_f**2)


def d3logpdf_dlink3(link_f, y, backend: Backend = NUMPY):
    """Third derivative wrt the rate: ``2 y / lambda**3``."""
    link_f = as_f64(backend, link_f)
    y = as_f64(backend, y)
    return 2 * y / (link_f) ** 3
