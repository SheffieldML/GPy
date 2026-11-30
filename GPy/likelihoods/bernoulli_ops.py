"""Pure Bernoulli likelihood primitives in link space (CIP-0016 Phase 4b).

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy.

The model maps the label 0 to -1 (``Bernoulli._preprocess_values``), so ``y == 1`` selects the
success branch and every other value the failure branch, as in the class.

The probit latent-space methods and the EP moments need ``log_ndtr`` and the Cody helpers. They
stay on the class for now; the backend has no special functions (see the Phase 4b task).

Numerical warnings and the ``FloatingPointError`` on infinite second derivatives belong to the
class, not the ops, so the ops trace under JAX.
"""

from __future__ import annotations

from ..util.backend import NUMPY, Backend, as_f64


def _success_or_failure(inv_link_f, y, xp):
    """``inv_link_f`` where ``y == 1``, else ``1 - inv_link_f``."""
    return xp.where(y == 1, inv_link_f, 1.0 - inv_link_f)


def logpdf_link(inv_link_f, y, backend: Backend = NUMPY):
    """Bernoulli log likelihood given the inverse link ``p = lambda(f)``."""
    xp = backend.xp
    inv_link_f = as_f64(backend, inv_link_f)
    y = as_f64(backend, y)
    p = _success_or_failure(inv_link_f, y, xp)
    return xp.log(xp.clip(p, 0.0, 1.0))


def dlogpdf_dlink(inv_link_f, y, backend: Backend = NUMPY):
    """Gradient of ``logpdf_link`` wrt the inverse link: ``y/p - (1-y)/(1-p)`` with ``p`` clipped away from 0 and 1."""
    xp = backend.xp
    inv_link_f = as_f64(backend, inv_link_f)
    y = as_f64(backend, y)
    ff = xp.clip(inv_link_f, 1e-300, 1 - 1e-300)
    denom = xp.where(y == 1, ff, -(1 - ff))
    return 1.0 / denom


def d2logpdf_dlink2(inv_link_f, y, backend: Backend = NUMPY):
    """Second derivative wrt the inverse link: ``-1 / p**2`` on the success or failure branch."""
    xp = backend.xp
    inv_link_f = as_f64(backend, inv_link_f)
    y = as_f64(backend, y)
    arg = _success_or_failure(inv_link_f, y, xp)
    return -1.0 / xp.square(xp.clip(arg, 1e-300, 1e300))


def d3logpdf_dlink3(inv_link_f, y, backend: Backend = NUMPY):
    """Third derivative wrt the inverse link: ``+2 / p**3`` on success, ``-2 / p**3`` on failure."""
    xp = backend.xp
    inv_link_f = as_f64(backend, inv_link_f)
    y = as_f64(backend, y)
    arg = xp.clip(_success_or_failure(inv_link_f, y, xp), 1e-300, 1e300)
    return xp.where(y == 1, 2.0 / (arg**3), -2.0 / (arg**3))
