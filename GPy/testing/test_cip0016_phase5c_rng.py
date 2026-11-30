"""CIP-0016 Phase 5c: explicit ``rng`` in inference, MCMC, stochastics, initialisation and kernels.

Each stochastic call site accepts ``rng=None``. These tests check that an explicit seed or
generator makes the draws reproducible and independent of the global ``numpy.random`` state,
and that ``rng=None`` still uses the global state.
"""

import numpy as np

import GPy
from GPy.inference.latent_function_inference import EP
from GPy.inference.latent_function_inference.inferenceX import infer_newX
from GPy.inference.mcmc import HMC, Metropolis_Hastings
from GPy.inference.optimization.stochastics import SparseGPStochastics
from GPy.util.initialization import initialize_latent
from GPy.util.misc import kmm_init


def _data(n=30, seed=0):
    rs = np.random.RandomState(seed)
    X = rs.randn(n, 2)
    Y = (X[:, :1] + 0.3 * rs.randn(n, 1) > 0).astype(float)
    return X, Y


def test_ep_explicit_rng_is_independent_of_global_seed():
    X, Y = _data()

    def run(global_seed):
        np.random.seed(global_seed)
        m = GPy.models.GPClassification(X, Y, inference_method=EP(max_iters=5, rng=5))
        return float(m.log_likelihood())

    assert run(1) == run(99)


def test_ep_rng_none_keeps_global_state_attribute():
    assert EP().rng is None
    assert type(EP(rng=11).rng).__name__ == "Generator"


def test_hmc_explicit_rng_reproducible():
    X, Y = _data()
    m = GPy.models.GPRegression(X[:, :1], Y)
    m.kern.lengthscale.set_prior(GPy.priors.Gamma(1.0, 1.0))
    m.kern.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    m.Gaussian_noise.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    start = m.optimizer_array.copy()

    def run(global_seed):
        np.random.seed(global_seed)
        m.optimizer_array = start
        return HMC(m, stepsize=1e-2, rng=3).sample(num_samples=3, hmc_iters=3)

    np.testing.assert_array_equal(run(1), run(2))


def test_metropolis_hastings_explicit_rng_reproducible():
    X, Y = _data()
    m = GPy.models.GPRegression(X[:, :1], Y)
    m.kern.lengthscale.set_prior(GPy.priors.Gamma(1.0, 1.0))
    m.kern.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    m.Gaussian_noise.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    start = m.optimizer_array.copy()

    def run(global_seed):
        np.random.seed(global_seed)
        m.optimizer_array = start
        sampler = Metropolis_Hastings(m, rng=3)
        sampler.sample(Ntotal=20, Nburn=5, Nthin=1, tune=False)
        return np.array(sampler.chains[-1])

    np.testing.assert_array_equal(run(1), run(2))


def test_stochastics_explicit_rng_reproducible():
    rs = np.random.RandomState(0)
    X = rs.randn(20, 2)
    Y = rs.randn(20, 5)
    m = GPy.models.SparseGPRegression(X, Y, num_inducing=4)

    def batch(seed):
        d = SparseGPStochastics(m, batchsize=3, rng=seed).d
        return [(list(dims), np.asarray(mask).tolist()) for dims, mask in d]

    assert batch(7) == batch(7)


def test_initialize_latent_explicit_rng_reproducible():
    rs = np.random.RandomState(0)
    Y = rs.randn(25, 4)

    np.random.seed(1)
    x_a, _ = initialize_latent("random", 2, Y, rng=7)
    np.random.seed(2)
    x_b, _ = initialize_latent("random", 2, Y, rng=7)
    np.testing.assert_array_equal(x_a, x_b)

    x_c, _ = initialize_latent("random", 2, Y, rng=8)
    assert not np.array_equal(x_a, x_c)


def test_kmm_init_explicit_rng_reproducible():
    X = np.random.RandomState(0).randn(50, 2)
    np.random.seed(1)
    a = kmm_init(X, 5, rng=3)
    np.random.seed(2)
    b = kmm_init(X, 5, rng=3)
    np.testing.assert_array_equal(a, b)


def test_infer_newX_rand_init_explicit_rng_reproducible():
    X, Y = _data(40)
    m = GPy.models.GPRegression(X, Y[:, :1])
    Y_new = m.Y[:3].copy()

    np.random.seed(1)
    x_a, _ = infer_newX(m, Y_new, optimize=False, init="rand", rng=9)
    np.random.seed(2)
    x_b, _ = infer_newX(m, Y_new, optimize=False, init="rand", rng=9)
    np.testing.assert_array_equal(np.asarray(x_a), np.asarray(x_b))
