"""CIP-0017 Phase 4a: the optimiser's gradient transform runs on a held parameter tree.

The held tree is built from the root model's structure and reads the live
``param_array`` values. These tests check that it agrees bit-for-bit with
paramz's ``_transform_gradients``, that optimiser writes keep it, that structural
mutations drop it, and that an optimisation takes the same path as paramz's.
"""

import pickle

import numpy as np
import pytest

import GPy
from GPy.core.parameterization.parameter_tree import (
    _HELD_TREE,
    _PARAMZ_TRANSFORM_GRADIENTS,
    CHECK_PARAMETER_TREE,
)


def _gp(seed=0):
    rng = np.random.RandomState(seed)
    X = rng.rand(30, 2)
    Y = np.sin(X[:, :1]) + 0.1 * rng.randn(30, 1)
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(2, ARD=True) + GPy.kern.White(2))
    m.kern.rbf.lengthscale.constrain_bounded(0.1, 5.0)
    m.kern.white.variance.fix()
    m.likelihood.variance.constrain_positive()
    m.kern.rbf.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    return m


def _sparse(seed=1):
    rng = np.random.RandomState(seed)
    X = rng.rand(60, 2)
    Y = np.sin(X[:, :1]) + 0.1 * rng.randn(60, 1)
    m = GPy.models.SparseGPRegression(X, Y, num_inducing=8)
    m.inducing_inputs.fix()
    return m


def _mixed(seed=2):
    rng = np.random.RandomState(seed)
    X = rng.rand(25, 2)
    Y = rng.randn(25, 1)
    kern = GPy.kern.RBF(2, ARD=True) + GPy.kern.Matern32(2, ARD=True) + GPy.kern.Bias(2)
    m = GPy.models.GPRegression(X, Y, kern)
    m.kern.rbf.lengthscale.constrain_negative()
    m.kern.Mat32.variance.constrain_bounded(0.5, 4.0)
    m.kern.bias.variance.fix()
    m.likelihood.variance.set_prior(GPy.priors.LogGaussian(0.0, 1.0))
    return m


def _paramz_transform(m, g):
    return np.asarray(_PARAMZ_TRANSFORM_GRADIENTS(m, np.array(g, dtype=np.float64, copy=True)))


def _assert_same_transform(m, rng):
    g = rng.randn(m.param_array.size)
    held = m._transform_gradients(g)
    expected = _paramz_transform(m, g)
    assert held.tobytes() == expected.tobytes()


@pytest.mark.parametrize("make", [_gp, _sparse, _mixed])
def test_held_transform_matches_paramz_bit_for_bit(make):
    m = make()
    rng = np.random.RandomState(7)
    for _ in range(5):
        _assert_same_transform(m, rng)


def test_optimiser_write_keeps_the_held_tree():
    m = _gp()
    rng = np.random.RandomState(3)
    m._transform_gradients(rng.randn(m.param_array.size))
    held = m.__dict__[_HELD_TREE]
    for _ in range(3):
        m.optimizer_array = m.optimizer_array + 0.01 * rng.randn(m.optimizer_array.size)
        m._transform_gradients(rng.randn(m.param_array.size))
        assert m.__dict__[_HELD_TREE] is held
    _assert_same_transform(m, rng)


@pytest.mark.skipif(CHECK_PARAMETER_TREE, reason="check mode reads the held tree to verify it, so it is built on read")
def test_held_tree_is_built_lazily_and_not_on_read():
    m = _gp()
    _ = m.optimizer_array
    assert _HELD_TREE not in m.__dict__
    m._transform_gradients(np.zeros(m.param_array.size))
    assert _HELD_TREE in m.__dict__


MUTATIONS = {
    "fix_likelihood_variance": lambda m: m.likelihood.variance.fix(),
    "unfix_white_variance": lambda m: m.kern.white.variance.unfix(),
    "bare_unconstrain_child": lambda m: m.kern.rbf.variance.unconstrain(),
    "constrain_bounded_child": lambda m: m.kern.rbf.lengthscale.constrain_bounded(0.2, 3.0),
    "constrain_positive_child": lambda m: m.kern.rbf.lengthscale.constrain_positive(),
    "set_prior_child": lambda m: m.kern.rbf.lengthscale.set_prior(GPy.priors.Gamma(2.0, 2.0)),
    "unset_prior_child": lambda m: m.kern.rbf.variance.unset_priors(),
    "constrain_fixed_root_kernel": lambda m: m.kern.constrain_fixed(),
    "unconstrain_root_kernel": lambda m: m.kern.unconstrain(),
    "unconstrain_positive_child": lambda m: m.likelihood.variance.unconstrain_positive(),
    "link_new_parameter": lambda m: m.kern.link_parameter(GPy.core.Param("extra", 1.0)),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_structural_mutation_drops_the_held_tree(name):
    m = _gp()
    rng = np.random.RandomState(11)
    m._transform_gradients(rng.randn(m.param_array.size))
    assert _HELD_TREE in m.__dict__
    MUTATIONS[name](m)
    assert _HELD_TREE not in m.__dict__
    _assert_same_transform(m, rng)


def test_pickle_round_trip_keeps_the_transform():
    m = _mixed()
    rng = np.random.RandomState(5)
    m._transform_gradients(rng.randn(m.param_array.size))
    clone = pickle.loads(pickle.dumps(m))
    g = rng.randn(m.param_array.size)
    assert clone._transform_gradients(g).tobytes() == m._transform_gradients(g).tobytes()
    _assert_same_transform(clone, rng)


def test_optimisation_matches_paramz_transform():
    """Optimising with the held tree reaches the same point as paramz's transform."""
    held_model = _mixed()
    paramz_model = _mixed()
    paramz_model._transform_gradients = lambda g: _paramz_transform(paramz_model, g)
    held_model.optimize(max_iters=40)
    paramz_model.optimize(max_iters=40)
    assert held_model.param_array.tobytes() == paramz_model.param_array.tobytes()
