"""CIP-0016 Phase 4d: Laplace mode finding and parallel EP as pure functions (experiment).

The experiment lives in ``cip/cip0016/experiments/phase4_laplace_ep.py``, outside the package.
These tests load it by path and check it against GPy's ``Laplace`` and ``EP(parallel_updates=True)``
on non-separable data, check that the fixed budgets freeze, and check JAX parity where JAX is
installed. Separable data is not run through GPy's EP, because GPy's EP has no iteration cap and
does not return there; the barrier is recorded by ``test_ep_separable_does_not_freeze``.
"""

import importlib.util
import re
from functools import partial

import numpy as np
import pytest

import GPy
from GPy.inference.latent_function_inference import EP, Laplace
from GPy.testing._checkout import IN_CHECKOUT, NOT_IN_CHECKOUT, REPO
from GPy.testing._jax_support import jax_backend
from GPy.util.backend import NUMPY

if not IN_CHECKOUT:
    pytest.skip(NOT_IN_CHECKOUT, allow_module_level=True)

_EXPERIMENT = REPO / "cip/cip0016/experiments/phase4_laplace_ep.py"


def _load_experiment():
    spec = importlib.util.spec_from_file_location("phase4_laplace_ep", _EXPERIMENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ex = _load_experiment()


def _problem(N=20, variance=2.0, lengthscale=1.0, seed=7):
    """Probit labels drawn from a smooth latent function. Non-separable for these settings."""
    from scipy.special import ndtr

    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(-3, 3, size=(N, 1)), axis=0)
    f_true = 2.0 * np.sin(X[:, 0])
    y = (rng.uniform(size=N) < ndtr(f_true)).astype(float)
    kern = GPy.kern.RBF(1, variance=variance, lengthscale=lengthscale)
    return X, y, kern, kern.K(X)


def _gpy_laplace(kern, X, y):
    lap = Laplace()
    lap._mode_finding_tolerance = 1e-10
    lap._mode_finding_max_iter = 200
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lml, _ = lap.inference(kern, X, GPy.likelihoods.Bernoulli(), y[:, None])
    return lap, float(lml)


def _gpy_ep(kern, X, y, K):
    N = len(y)
    ep = EP(epsilon=1e-12, delta=1.0, parallel_updates=True, ep_mode="nested")
    np.random.seed(0)
    post, ga, _, log_Z_tilde = ep.expectation_propagation(np.zeros(N), K, y[:, None], GPy.likelihoods.Bernoulli(), None)
    lml, _ = ep._ep_marginal(np.zeros(N), K, ga, log_Z_tilde)
    return post, ga, float(lml)


# ---------------------------------------------------------------- against GPy


@pytest.mark.parametrize(
    "N, variance, lengthscale, seed",
    [(20, 2.0, 1.0, 7), (60, 0.5, 1.0, 11), (60, 20.0, 3.0, 5)],
)
def test_laplace_matches_gpy(N, variance, lengthscale, seed):
    X, y, kern, K = _problem(N, variance, lengthscale, seed)
    lap_gpy, lml_gpy = _gpy_laplace(kern, X, y)
    lap = ex.laplace_mode(K, y, n_iter=50, tol=1e-12)
    np.testing.assert_allclose(lap.f_hat, lap_gpy.f_hat[:, 0], atol=1e-8)
    assert abs(float(lap.log_marginal) - lml_gpy) < 1e-8


@pytest.mark.parametrize(
    "N, variance, lengthscale, seed",
    [(20, 2.0, 1.0, 7), (60, 0.5, 1.0, 11), (60, 20.0, 3.0, 5)],
)
def test_ep_parallel_matches_gpy(N, variance, lengthscale, seed):
    X, y, kern, K = _problem(N, variance, lengthscale, seed)
    post_gpy, ga_gpy, lml_gpy = _gpy_ep(kern, X, y, K)
    ep = ex.ep_parallel(K, y, n_sweeps=500, damping=1.0, tol=1e-12)
    np.testing.assert_allclose(ep.tau, ga_gpy.tau, atol=1e-8)
    np.testing.assert_allclose(ep.mu, post_gpy.mu, atol=1e-8)
    assert abs(float(ep.log_marginal) - lml_gpy) < 1e-8


# ---------------------------------------------------------------- freezing


def test_laplace_freezes_before_budget():
    _, y, _, K = _problem()
    short = ex.laplace_mode(K, y, n_iter=30, tol=1e-10)
    long = ex.laplace_mode(K, y, n_iter=200, tol=1e-10)
    assert int(short.iterations) < 30
    assert int(short.iterations) == int(long.iterations)
    np.testing.assert_array_equal(short.f_hat, long.f_hat)
    assert float(short.log_marginal) == float(long.log_marginal)


def test_ep_freezes_before_budget():
    _, y, _, K = _problem()
    short = ex.ep_parallel(K, y, n_sweeps=100, damping=1.0, tol=1e-10)
    long = ex.ep_parallel(K, y, n_sweeps=400, damping=1.0, tol=1e-10)
    assert int(short.sweeps) < 100
    assert int(short.sweeps) == int(long.sweeps)
    np.testing.assert_array_equal(short.tau, long.tau)
    assert float(short.log_marginal) == float(long.log_marginal)


def test_laplace_budget_too_small_reports_no_freeze():
    _, y, _, K = _problem()
    lap = ex.laplace_mode(K, y, n_iter=2, tol=1e-12)
    assert int(lap.iterations) == 2


# ---------------------------------------------------------------- barrier on separable data


def test_laplace_separable_converges():
    N = 60
    X = np.linspace(-3, 3, N)[:, None]
    y = (X[:, 0] > 0.0).astype(float)
    K = GPy.kern.RBF(1, variance=200.0, lengthscale=3.0).K(X)
    with np.errstate(all="ignore"):
        lap = ex.laplace_mode(K, y, n_iter=200, tol=1e-12)
    assert np.isfinite(float(lap.log_marginal))
    assert int(lap.iterations) < 200


def test_ep_separable_does_not_freeze():
    """Barrier: parallel EP with damping 1 does not freeze on separable data at N=60, variance 200.

    The sites keep moving until the precision floor is reached, and the sweep budget runs out.
    GPy's EP does not return on this problem at all (no iteration cap), so there is no GPy value
    to compare against. See cip/cip0016/notes/phase4-experiments.md.
    """
    N = 60
    X = np.linspace(-3, 3, N)[:, None]
    y = (X[:, 0] > 0.0).astype(float)
    K = GPy.kern.RBF(1, variance=200.0, lengthscale=3.0).K(X)
    with np.errstate(all="ignore"):
        ep = ex.ep_parallel(K, y, n_sweeps=300, damping=1.0, tol=1e-12)
    assert int(ep.sweeps) == 300
    assert float(np.min(ep.tau)) < 1e-6


# ---------------------------------------------------------------- JAX


def test_laplace_jax_matches_numpy():
    _, y, _, K = _problem()
    _, jnp, backend = jax_backend()
    ref = ex.laplace_mode(K, y, n_iter=30, tol=1e-10)
    got = ex.laplace_mode(jnp.asarray(K), jnp.asarray(y), n_iter=30, tol=1e-10, backend=backend)
    np.testing.assert_allclose(np.asarray(got.f_hat), ref.f_hat, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(float(got.log_marginal), float(ref.log_marginal), rtol=1e-10)


def test_laplace_jit_matches_eager_jax():
    _, y, _, K = _problem()
    jax, jnp, backend = jax_backend()
    fn = partial(ex.laplace_mode, n_iter=30, tol=1e-10, backend=backend)
    eager = fn(jnp.asarray(K), jnp.asarray(y))
    jitted = jax.jit(fn)(jnp.asarray(K), jnp.asarray(y))
    np.testing.assert_allclose(np.asarray(jitted.f_hat), np.asarray(eager.f_hat), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(float(jitted.log_marginal), float(eager.log_marginal), rtol=1e-10)


def test_ep_jax_matches_numpy():
    _, y, _, K = _problem()
    _, jnp, backend = jax_backend()
    ref = ex.ep_parallel(K, y, n_sweeps=200, damping=1.0, tol=1e-10)
    got = ex.ep_parallel(jnp.asarray(K), jnp.asarray(y), n_sweeps=200, damping=1.0, tol=1e-10, backend=backend)
    np.testing.assert_allclose(np.asarray(got.tau), ref.tau, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(float(got.log_marginal), float(ref.log_marginal), rtol=1e-8)


def test_ep_jit_matches_eager_jax():
    _, y, _, K = _problem()
    jax, jnp, backend = jax_backend()
    # The budget is unrolled under jit, so compile time grows with it. 40 sweeps is past the freeze.
    fn = partial(ex.ep_parallel, n_sweeps=40, damping=1.0, tol=1e-10, backend=backend)
    eager = fn(jnp.asarray(K), jnp.asarray(y))
    jitted = jax.jit(fn)(jnp.asarray(K), jnp.asarray(y))
    np.testing.assert_allclose(np.asarray(jitted.tau), np.asarray(eager.tau), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(float(jitted.log_marginal), float(eager.log_marginal), rtol=1e-10)


def test_laplace_grad_wrt_scale_matches_finite_differences():
    """d log p / d variance through the unrolled Laplace iteration matches finite differences."""
    _, y, _, K1 = _problem()
    jax, jnp, backend = jax_backend()
    K1j = jnp.asarray(K1)
    yj = jnp.asarray(y)

    def lml_jax(theta):
        return ex.laplace_mode(theta * K1j, yj, n_iter=30, tol=1e-12, backend=backend).log_marginal

    def lml_np(theta):
        return float(ex.laplace_mode(theta * K1, y, n_iter=30, tol=1e-12).log_marginal)

    theta = 2.0
    g = float(jax.grad(lml_jax)(theta))
    h = 1e-6
    fd = (lml_np(theta + h) - lml_np(theta - h)) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)


def test_laplace_grad_wrt_K_matches_gpy():
    """Symmetric part of unrolled JAX dL_dK and kernel parameter gradients match GPy's Laplace."""
    X, y, kern, K = _problem()
    jax, jnp, backend = jax_backend()
    lap_gpy = Laplace()
    lap_gpy._mode_finding_tolerance = 1e-12
    lap_gpy._mode_finding_max_iter = 200
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, grad_gpy = lap_gpy.inference(kern, X, GPy.likelihoods.Bernoulli(), y[:, None])
    dK_gpy = grad_gpy["dL_dK"]

    yj = jnp.asarray(y)

    def lml(Km):
        return ex.laplace_mode(Km, yj, n_iter=30, tol=1e-12, backend=backend).log_marginal

    dK_jax = np.asarray(jax.grad(lml)(jnp.asarray(K)))
    sym = lambda A: 0.5 * (A + A.T)
    np.testing.assert_allclose(sym(dK_jax), sym(dK_gpy), atol=1e-10, rtol=1e-10)

    k_gpy = kern.copy()
    k_gpy.update_gradients_full(dK_gpy, X)
    k_jax = kern.copy()
    k_jax.update_gradients_full(dK_jax, X)
    np.testing.assert_allclose(k_jax.gradient, k_gpy.gradient, atol=1e-10, rtol=1e-10)


def test_ep_grad_wrt_K_matches_gpy_at_tight_tolerance():
    """Unrolled JAX dL_dK agrees with GPy's envelope-theorem EP gradient once sites converge tightly."""
    X, y, kern, K = _problem()
    jax, jnp, backend = jax_backend()
    ep_gpy = EP(epsilon=1e-24, delta=1.0, parallel_updates=True, ep_mode="nested", max_iters=60)
    np.random.seed(0)
    _, _, grad_gpy = ep_gpy.inference(kern, X, GPy.likelihoods.Bernoulli(), y[:, None])
    dK_gpy = grad_gpy["dL_dK"]

    yj = jnp.asarray(y)

    def lml(Km):
        return ex.ep_parallel(Km, yj, n_sweeps=40, damping=1.0, tol=1e-24, backend=backend).log_marginal

    dK_jax = np.asarray(jax.grad(lml)(jnp.asarray(K)))
    sym = lambda A: 0.5 * (A + A.T)
    np.testing.assert_allclose(sym(dK_jax), dK_gpy, atol=1e-10, rtol=1e-10)

    k_gpy = kern.copy()
    k_gpy.update_gradients_full(dK_gpy, X)
    k_jax = kern.copy()
    k_jax.update_gradients_full(dK_jax, X)
    np.testing.assert_allclose(k_jax.gradient, k_gpy.gradient, atol=1e-10, rtol=1e-10)


# ---------------------------------------------------------------- dtype and source rules


def test_float32_input_gives_float64_output():
    _, y, _, K = _problem()
    lap = ex.laplace_mode(K.astype(np.float32), y.astype(np.float32), n_iter=30)
    ep = ex.ep_parallel(K.astype(np.float32), y.astype(np.float32), n_sweeps=50)
    assert np.asarray(lap.f_hat).dtype == np.float64
    assert np.asarray(ep.tau).dtype == np.float64


def test_default_backend_is_numpy():
    _, y, _, K = _problem()
    a = ex.laplace_mode(K, y, n_iter=30)
    b = ex.laplace_mode(K, y, n_iter=30, backend=NUMPY)
    np.testing.assert_array_equal(a.f_hat, b.f_hat)


def test_experiment_uses_no_randomness_or_while_loops():
    # The solver section (everything before the report) uses no randomness. The example problem
    # and the GPy comparison in the report are seeded.
    source = _EXPERIMENT.read_text()
    solvers = source.split("# ---------------------------------------------------------------- report")[0]
    assert "np.random" not in solvers
    assert not re.search(r"^\s*while\s", source, flags=re.MULTILINE)
