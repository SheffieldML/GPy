"""Pure Bernoulli likelihood primitives (CIP-0016 Phase 4b).

Each function takes ``backend`` (CIP-0016 rule R6); the default is NumPy. The special functions
come from ``backend.special`` (``log_ndtr``, ``ndtr``, and the Cody helpers for the EP moments),
so the ops trace under JAX.

Two families live here:

* link space (``logpdf_link`` and its derivatives), which takes the inverse link ``lambda(f)``;
* probit and Heaviside, in latent space (``*_probit``), the EP moment matching
  (``moments_match_ep_*``), the Gauss-Hermite variational expectations, and the predictive mean.

The model maps the label 0 to -1 (``Bernoulli._preprocess_values``), so ``y == 1`` selects the
success branch and every other value the failure branch, as in the class.

Numerical warnings, the ``FloatingPointError`` on infinite second derivatives, and the
``ValueError`` on an unknown label or link stay with the class, so the ops trace under JAX.
"""

from __future__ import annotations

from ..util.backend import NUMPY, Backend, as_f64

# The smallest positive normal float64, as a literal so the ops need no NumPy.
_TINY = 2.2250738585072014e-308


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


# ---------------------------------------------------------------- probit, latent space


def _probit_sign(y, xp):
    return xp.where(y == 1, 1.0, -1.0)


def _probit_alpha(z, backend: Backend):
    """``phi(z) / Phi(z)`` in log space, so it stays finite in the left tail."""
    xp = backend.xp
    return xp.exp(-0.5 * z**2 - 0.5 * xp.log(2 * xp.pi) - backend.special.log_ndtr(z))


def logpdf_probit(f, y, backend: Backend = NUMPY):
    """Probit log likelihood in latent space: ``log Phi(+-f)`` via ``log_ndtr``."""
    xp = backend.xp
    f = as_f64(backend, f)
    y = as_f64(backend, y)
    z = xp.where(y == 1, f, -f)
    return backend.special.log_ndtr(z)


def dlogpdf_df_probit(f, y, backend: Backend = NUMPY):
    """``d/df log p(y|f)`` for the probit link: ``+-phi(z)/Phi(z)`` with ``z = +-f``."""
    f = as_f64(backend, f)
    y = as_f64(backend, y)
    sign = _probit_sign(y, backend.xp)
    return sign * _probit_alpha(sign * f, backend)


def d2logpdf_df2_probit(f, y, backend: Backend = NUMPY):
    """``d2/df2 log p(y|f)`` for the probit link: ``-alpha (z + alpha)``."""
    f = as_f64(backend, f)
    y = as_f64(backend, y)
    z = _probit_sign(y, backend.xp) * f
    alpha = _probit_alpha(z, backend)
    return -alpha * (z + alpha)


def d3logpdf_df3_probit(f, y, backend: Backend = NUMPY):
    """``d3/df3 log p(y|f)`` for the probit link: ``sign * alpha [(z+alpha)(z+2 alpha) - 1]``."""
    f = as_f64(backend, f)
    y = as_f64(backend, y)
    sign = _probit_sign(y, backend.xp)
    z = sign * f
    alpha = _probit_alpha(z, backend)
    d3_dz3 = alpha * ((z + alpha) * (z + 2.0 * alpha) - 1.0)
    return sign * d3_dz3


# ---------------------------------------------------------------- EP moment matching


def moments_match_ep_probit(sign, tau, v, backend: Backend = NUMPY):
    """EP tilted moments for the probit link.

    ``sign`` is +1 for a success and -1 for a failure. Returns ``(Z_hat, mu_hat, sigma2_hat)``,
    where ``Z_hat = exp(log Z_hat)``.

    For ``z < 0``, ``sigma2`` is rewritten with Seeger's helper ``Q = -z / phi`` to avoid the
    cancellation in ``alpha (z + alpha)``. The two forms are chosen per element with ``xp.where``.
    """
    xp = backend.xp
    sign = as_f64(backend, sign)
    tau = as_f64(backend, tau)
    v = as_f64(backend, v)
    special = backend.special

    z = sign * v / xp.sqrt(tau**2 + tau)
    phi = special.deriv_log_cdf_normal(z)
    log_Z_hat = special.log_cdf_normal(z)
    mu_hat = v / tau + sign * phi / xp.sqrt(tau**2 + tau)

    den = tau * (tau + 1.0)
    use_q = (z < 0.0) & (phi != 0.0)
    # Guard the unselected lanes so no division by zero reaches the output.
    phi_safe = xp.where(use_q, phi, 1.0)
    Q = -z / phi_safe
    Q_safe = xp.where(use_q, Q, 1.0)
    alpha_z_q = -(z * z) / Q_safe * (1.0 - 1.0 / Q_safe)
    alpha_z_plain = phi * (z + phi)
    alpha_z_term = xp.where(use_q, alpha_z_q, alpha_z_plain)

    sigma2_raw = ((tau + 1.0) - alpha_z_term) / den
    # A non-finite or non-positive sigma2 is roundoff: use the smallest normal float.
    # Otherwise cap it at 1/tau.
    capped = xp.where(sigma2_raw > 1.0 / tau, 1.0 / tau, sigma2_raw)
    sigma2_hat = xp.where(~xp.isfinite(sigma2_raw) | (sigma2_raw <= 0.0), _TINY, capped)

    return xp.exp(log_Z_hat), mu_hat, sigma2_hat


def moments_match_ep_heaviside(sign, tau, v, backend: Backend = NUMPY):
    """EP tilted moments for the Heaviside link. Returns ``(Z_hat, mu_hat, sigma2_hat)``."""
    xp = backend.xp
    sign = as_f64(backend, sign)
    tau = as_f64(backend, tau)
    v = as_f64(backend, v)
    special = backend.special

    z = sign * v / xp.sqrt(tau)
    phi = special.deriv_log_cdf_normal(z)
    log_Z_hat = special.log_cdf_normal(z)
    mu_hat = v / tau + sign * phi / xp.sqrt(tau)
    sigma2_hat = (1.0 - z * phi - xp.square(phi)) / tau

    return xp.exp(log_Z_hat), mu_hat, sigma2_hat


# ---------------------------------------------------------------- variational expectations


def variational_expectations_probit(Y, m, v, gh_x, gh_w, backend: Backend = NUMPY):
    """Gauss-Hermite expectations of ``log Phi(+-f)`` under ``f ~ N(m, v)``, per point.

    ``m``, ``v`` and ``Y`` are flat. ``gh_w`` must already be divided by ``sqrt(pi)``. Returns
    ``(F, dF_dm, dF_dv)``, each flat.
    """
    xp = backend.xp
    Y = as_f64(backend, Y)
    m = as_f64(backend, m)
    v = as_f64(backend, v)
    gh_x = as_f64(backend, gh_x)
    gh_w = as_f64(backend, gh_w)

    Ysign = xp.where(Y == 1, 1.0, -1.0)
    X = gh_x[None, :] * xp.sqrt(2.0 * v[:, None]) + (m * Ysign)[:, None]
    # log Phi(X) and phi(X)/Phi(X) in log space, so they stay accurate where Phi(X) underflows
    log_p = backend.special.log_ndtr(X)
    F = xp.dot(log_p, gh_w)
    NoverP = xp.exp(-0.5 * X**2 - 0.5 * xp.log(2 * xp.pi) - log_p)
    dF_dm = xp.dot(NoverP * Ysign[:, None], gh_w)
    dF_dv = -0.5 * xp.dot(NoverP**2 + NoverP * X, gh_w)
    return F, dF_dm, dF_dv


# ---------------------------------------------------------------- predictive mean


def predictive_mean_probit(mu, variance, backend: Backend = NUMPY):
    """``Phi(mu / sqrt(1 + variance))``, the probit predictive mean."""
    xp = backend.xp
    mu = as_f64(backend, mu)
    variance = as_f64(backend, variance)
    return backend.special.ndtr(mu / xp.sqrt(1 + variance))


def predictive_mean_heaviside(mu, variance, backend: Backend = NUMPY):
    """``Phi(mu / sqrt(variance))``, the Heaviside predictive mean."""
    xp = backend.xp
    mu = as_f64(backend, mu)
    variance = as_f64(backend, variance)
    return backend.special.ndtr(mu / xp.sqrt(variance))
