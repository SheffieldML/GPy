# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

"""CIP-0017 Phase 2: the chain rule to the optimiser vector is computed on the tree."""

import numpy as np
import pytest

import GPy
from GPy.core.parameterization import parameter_tree as parameter_tree_module

_PARAMZ_TRANSFORM = parameter_tree_module._PARAMZ_TRANSFORM_GRADIENTS


def _same_bits(a, b):
    return np.asarray(a).tobytes() == np.asarray(b).tobytes()


def _gp(seed=0):
    rng = np.random.RandomState(seed)
    X = rng.rand(30, 2)
    Y = np.sin(X[:, :1]) + 0.1 * rng.randn(30, 1)
    kern = GPy.kern.RBF(2, ARD=True) + GPy.kern.White(2)
    m = GPy.models.GPRegression(X, Y, kern)
    m.kern.rbf.lengthscale.constrain_bounded(0.1, 5.0)
    m.kern.white.variance.fix()
    m.likelihood.variance.constrain_positive()
    m.kern.rbf.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    return m


def _sparse(seed=1):
    rng = np.random.RandomState(seed)
    X = rng.rand(40, 2)
    Y = np.sin(X[:, :1]) + 0.1 * rng.randn(40, 1)
    m = GPy.models.SparseGPRegression(X, Y, num_inducing=6)
    m.inducing_inputs.fix()
    return m


def _random_gradient(size, seed):
    return np.random.RandomState(seed).randn(size)


@pytest.mark.parametrize("make_model", [_gp, _sparse])
def test_tree_chain_rule_matches_paramz_bit_for_bit(make_model):
    m = make_model()
    m.optimizer_array = np.random.RandomState(7).randn(m.optimizer_array.size)
    g = _random_gradient(m.size, seed=8)
    expected = _PARAMZ_TRANSFORM(m, g.copy())
    assert _same_bits(m.parameter_tree.transform_gradients(g), expected)


def test_tree_chain_rule_matches_paramz_for_a_standalone_kernel():
    # A kernel used on its own is a highest parent, where paramz's _fixes_ is valid.
    k = GPy.kern.RBF(2, ARD=True) + GPy.kern.White(2)
    k.rbf.lengthscale.constrain_bounded(0.1, 5.0)
    k.white.variance.fix()
    k.optimizer_array = np.random.RandomState(9).randn(k.optimizer_array.size)
    g = _random_gradient(k.size, seed=10)
    expected = _PARAMZ_TRANSFORM(k, g.copy())
    assert _same_bits(k.parameter_tree.transform_gradients(g), expected)


def test_child_kernel_chain_rule_has_the_child_optimiser_size():
    # paramz's child-level _fixes_ is stale after a root write (indexable.py says to
    # call it on the highest parent), so the tree's child result is checked for shape.
    m = _gp()
    m.optimizer_array = np.random.RandomState(9).randn(m.optimizer_array.size)
    g = _random_gradient(m.kern.size, seed=10)
    out = m.kern.parameter_tree.transform_gradients(g)
    assert out.shape == m.kern.optimizer_array.shape


def test_tree_chain_rule_does_not_modify_its_input():
    m = _gp()
    g = _random_gradient(m.size, seed=11)
    before = g.copy()
    m.parameter_tree.transform_gradients(g)
    assert _same_bits(g, before)


def test_tree_chain_rule_drops_fixed_entries_and_scales_bounded_ones():
    m = _gp()
    g = np.ones(m.size)
    out = m.parameter_tree.transform_gradients(g)
    assert out.size == m.parameter_tree.flatten().size
    assert out.size < m.size  # the white variance is fixed
    assert np.all(np.isfinite(out))
    assert not np.allclose(out, 1.0)  # bounded and positive constraints scale the gradient


def test_tree_chain_rule_checks_length():
    m = _gp()
    with pytest.raises(ValueError):
        m.parameter_tree.transform_gradients(np.zeros(m.size + 1))


def test_split_returns_one_segment_per_leaf_in_order():
    m = _gp()
    tree = m.parameter_tree
    flat = np.arange(tree.size, dtype=float)
    segments = tree.split(flat)
    assert len(segments) == len(tree.leaves)
    assert _same_bits(np.concatenate(segments), flat)
    for leaf, segment in zip(tree.leaves, segments, strict=True):
        assert segment.size == leaf.size


def test_objective_gradients_still_agree_with_checkgrad():
    m = _gp()
    m.optimize(max_iters=20)
    assert m.checkgrad()


def test_chain_rule_after_optimisation_matches_paramz():
    m = _gp()
    m.optimize(max_iters=20)
    g = _random_gradient(m.size, seed=12)
    expected = _PARAMZ_TRANSFORM(m, g.copy())
    assert _same_bits(m.parameter_tree.transform_gradients(g), expected)
