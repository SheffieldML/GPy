"""CIP-0016 Phase 4d: Laplace mode finding and EP site updates as pure functions (experiment).

This is an experiment, not package code. Nothing in ``GPy`` imports it, and it does not change
``laplace.py`` or ``expectation_propagation.py``, as the CIP requires. It implements the two
inference steps for the Bernoulli probit likelihood as pure functions of plain arrays, with a
``backend`` argument (rule R6), so the same source runs under NumPy and JAX.

- Laplace: Newton mode finding in the stable form of Rasmussen and Williams, Algorithm 3.1. The
  iteration runs for a fixed number of steps. Once the objective has converged the iterate is
  frozen with ``xp.where``, so there is no ``while`` loop and no line search.
- EP: the parallel site update (every site is updated from the same posterior, with damping),
  run for a fixed number of sweeps with the same freeze rule. GPy's ``EP(parallel_updates=True)``
  does the same update, so it is the parity reference.

The barriers this experiment hit are recorded in ``cip/cip0016/notes/phase4-experiments.md``.

Run ``python cip/cip0016/experiments/phase4_laplace_ep.py`` to print the parity numbers.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from GPy.likelihoods import bernoulli_ops
from GPy.util.backend import NUMPY, Backend, as_f64

LOG_2_PI = np.log(2 * np.pi)
EP_TAU_FLOOR = float(np.finfo(float).eps)  # the same site-precision floor GPy's EP uses


class LaplaceState(NamedTuple):
    """Laplace approximation at the mode (rule R7): a tuple of arrays and scalars."""

    f_hat: Any  # (N,) mode
    a: Any  # (N,) K^{-1} f_hat, GPy's woodbury_vector
    W: Any  # (N,) negative second derivative of log p(y|f) at the mode
    L: Any  # (N, N) lower Cholesky of I + W^{1/2} K W^{1/2}
    log_marginal: Any  # scalar
    iterations: Any  # Newton steps taken before the iterate froze


class EPState(NamedTuple):
    """Parallel EP approximation (rule R7)."""

    tau: Any  # (N,) site precisions
    v: Any  # (N,) site natural means
    mu: Any  # (N,) posterior mean
    Sigma: Any  # (N, N) posterior covariance
    log_marginal: Any  # scalar
    sweeps: Any  # sweeps taken before the sites froze


# ---------------------------------------------------------------- Laplace


def _curvature(K, f, y, backend: Backend):
    """W = -d2 log p(y|f) at f, and L = chol(I + W^{1/2} K W^{1/2})."""
    xp = backend.xp
    W = xp.maximum(-bernoulli_ops.d2logpdf_df2_probit(f, y, backend), 0.0)
    sW = xp.sqrt(W)
    B = xp.eye(K.shape[0]) + sW[:, None] * K * sW[None, :]
    return W, backend.cholesky(B)


def _newton_step(K, f, y, backend: Backend):
    """One Newton step in the stable form (R&W Algorithm 3.1). Returns the new (f, a)."""
    xp = backend.xp
    W, L = _curvature(K, f, y, backend)
    sW = xp.sqrt(W)
    b = W * f + bernoulli_ops.dlogpdf_df_probit(f, y, backend)
    t = backend.solve_triangular(L, sW * (K @ b))
    u = backend.solve_triangular(L, t, trans=True)
    a = b - sW * u
    return K @ a, a


def _laplace_objective(a, f, y, backend: Backend):
    xp = backend.xp
    return -0.5 * xp.sum(a * f) + xp.sum(bernoulli_ops.logpdf_probit(f, y, backend))


def laplace_mode(K, y, n_iter=30, tol=1e-10, backend: Backend = NUMPY) -> LaplaceState:
    """Laplace approximation for a Bernoulli probit GP, with a fixed iteration budget.

    ``K`` is the prior covariance ``(N, N)``, ``y`` is ``(N,)`` with labels in {0, 1}.
    The iterate starts at zero. A step is accepted until the change in the objective is below
    ``tol``. The step that meets the test is accepted, and later steps are not taken.
    """
    xp = backend.xp
    K = as_f64(backend, K)
    y = as_f64(backend, y)
    N = K.shape[0]
    f = xp.zeros(N)
    a = xp.zeros(N)
    obj = _laplace_objective(a, f, y, backend)
    done = xp.asarray(False)
    count = xp.asarray(0)
    for _ in range(n_iter):
        f_new, a_new = _newton_step(K, f, y, backend)
        obj_new = _laplace_objective(a_new, f_new, y, backend)
        converged_now = xp.abs(obj_new - obj) < tol
        f = xp.where(done, f, f_new)
        a = xp.where(done, a, a_new)
        obj = xp.where(done, obj, obj_new)
        count = count + xp.where(done, 0, 1)
        done = xp.logical_or(done, converged_now)
    W, L = _curvature(K, f, y, backend)
    lml = -0.5 * xp.sum(a * f) + xp.sum(bernoulli_ops.logpdf_probit(f, y, backend)) - xp.sum(xp.log(xp.diagonal(L)))
    return LaplaceState(f, a, W, L, lml, count)


# ---------------------------------------------------------------- EP


def _ep_posterior(K, tau, v, backend: Backend):
    """Posterior N(mu, Sigma) of the EP approximation with site precisions ``tau``."""
    xp = backend.xp
    N = K.shape[0]
    sroot = xp.sqrt(tau)
    B = xp.eye(N) + sroot[:, None] * K * sroot[None, :]
    L = backend.cholesky(B)
    V = backend.solve_triangular(L, sroot[:, None] * K)
    Sigma = K - V.T @ V
    aux = backend.solve_triangular(L, sroot * (K @ v))
    aux = backend.solve_triangular(L, aux, trans=True)
    alpha = v - sroot * aux
    mu = K @ alpha
    return mu, Sigma, L


def _ep_sweep(K, sign, tau, v, damping, backend: Backend):
    """One parallel EP sweep: all sites are updated from the same posterior, then damped."""
    xp = backend.xp
    mu, Sigma, _ = _ep_posterior(K, tau, v, backend)
    sig_d = xp.diagonal(Sigma)
    tau_cav = 1.0 / sig_d - tau
    v_cav = mu / sig_d - v
    _, mu_hat, s2_hat = bernoulli_ops.moments_match_ep_probit(sign, tau_cav, v_cav, backend)
    tau_target = 1.0 / s2_hat - tau_cav
    v_target = mu_hat / s2_hat - v_cav
    tau_new = xp.maximum((1.0 - damping) * tau + damping * tau_target, EP_TAU_FLOOR)
    v_new = (1.0 - damping) * v + damping * v_target
    return tau_new, v_new


def _ep_log_marginal(K, sign, tau, v, mu, Sigma, L, backend: Backend):
    """EP log marginal with zero prior mean, as in GPy's ``_log_Z_tilde`` and ``_ep_marginal``."""
    xp = backend.xp
    N = K.shape[0]
    sig_d = xp.diagonal(Sigma)
    tau_cav = 1.0 / sig_d - tau
    v_cav = mu / sig_d - v
    Z_hat, _, _ = bernoulli_ops.moments_match_ep_probit(sign, tau_cav, v_cav, backend)
    Z_tilde = xp.sum(
        xp.log(Z_hat)
        + 0.5 * LOG_2_PI
        + 0.5 * xp.log(1.0 + tau / tau_cav)
        - 0.5 * v**2 / (tau_cav + tau)
        + 0.5 * (v_cav * ((tau / tau_cav) * v_cav - 2.0 * v) / (tau_cav + tau))
    )
    quad = xp.sum(v * (Sigma @ v))
    return 0.5 * (-N * LOG_2_PI - 2.0 * xp.sum(xp.log(xp.diagonal(L))) + quad) + Z_tilde


def ep_parallel(K, y, n_sweeps=200, damping=1.0, tol=1e-10, backend: Backend = NUMPY) -> EPState:
    """Parallel EP for a Bernoulli probit GP, with a fixed sweep budget.

    ``y`` has labels in {0, 1}. Convergence uses the same test as GPy's ``EP._stop_criteria``:
    the mean squared change in ``tau`` and in ``v`` are both below ``tol``. The sweep that meets
    the test is accepted, and later sweeps are frozen.
    """
    xp = backend.xp
    K = as_f64(backend, K)
    y = as_f64(backend, y)
    N = K.shape[0]
    sign = xp.where(y == 1, 1.0, -1.0)
    tau = xp.zeros(N)
    v = xp.zeros(N)
    done = xp.asarray(False)
    count = xp.asarray(0)
    for _ in range(n_sweeps):
        tau_new, v_new = _ep_sweep(K, sign, tau, v, damping, backend)
        converged_now = xp.logical_and(
            xp.mean((tau_new - tau) ** 2) < tol,
            xp.mean((v_new - v) ** 2) < tol,
        )
        tau = xp.where(done, tau, tau_new)
        v = xp.where(done, v, v_new)
        count = count + xp.where(done, 0, 1)
        done = xp.logical_or(done, converged_now)
    mu, Sigma, L = _ep_posterior(K, tau, v, backend)
    lml = _ep_log_marginal(K, sign, tau, v, mu, Sigma, L, backend)
    return EPState(tau, v, mu, Sigma, lml, count)


# ---------------------------------------------------------------- report


def example_problem(N=20, seed=7):
    """A small probit classification problem with an RBF prior: ``(X, y, kern, K)``."""
    import GPy
    from scipy.special import ndtr

    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(-3, 3, size=(N, 1)), axis=0)
    f_true = 2.0 * np.sin(X[:, 0])
    y = (rng.uniform(size=N) < ndtr(f_true)).astype(float)
    kern = GPy.kern.RBF(1, variance=2.0, lengthscale=1.0)
    return X, y, kern, kern.K(X)


def _report():
    import warnings

    import GPy
    from GPy.inference.latent_function_inference import EP, Laplace

    X, y, kern, K = example_problem()
    N = len(y)
    lik = GPy.likelihoods.Bernoulli()

    lap_pure = laplace_mode(K, y, n_iter=50, tol=1e-12)
    lap_gpy = Laplace()
    lap_gpy._mode_finding_tolerance = 1e-10
    lap_gpy._mode_finding_max_iter = 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        post, lml_gpy, _ = lap_gpy.inference(kern, X, lik, y[:, None])
    print(f"Laplace (probit, N={N})")
    print(f"  pure iterations to freeze : {int(lap_pure.iterations)}")
    print(f"  |f_hat pure - GPy|        : {np.max(np.abs(lap_pure.f_hat - lap_gpy.f_hat[:, 0])):.3e}")
    print(f"  |log p pure - GPy|        : {abs(float(lap_pure.log_marginal) - float(lml_gpy)):.3e}")

    ep_pure = ep_parallel(K, y, n_sweeps=500, damping=1.0, tol=1e-12)
    ep_gpy = EP(epsilon=1e-12, delta=1.0, parallel_updates=True, ep_mode="nested")
    np.random.seed(0)
    post_p, ga, cav, log_Z_tilde = ep_gpy.expectation_propagation(np.zeros(N), K, y[:, None], lik, None)
    lml_ep_gpy, _ = ep_gpy._ep_marginal(np.zeros(N), K, ga, log_Z_tilde)
    print(f"EP (parallel, damping 1, N={N})")
    print(f"  pure sweeps to freeze     : {int(ep_pure.sweeps)}")
    print(f"  |tau pure - GPy|          : {np.max(np.abs(ep_pure.tau - ga.tau)):.3e}")
    print(f"  |mu pure - GPy|           : {np.max(np.abs(ep_pure.mu - post_p.mu)):.3e}")
    print(f"  |log Z pure - GPy|        : {abs(float(ep_pure.log_marginal) - float(lml_ep_gpy)):.3e}")


if __name__ == "__main__":
    _report()
