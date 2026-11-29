# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

"""CIP-0017 Phase 1: the parameter tree agrees with paramz's optimizer_array."""

import pickle

import numpy as np
import pytest

import GPy
from GPy.core.parameterization import parameter_tree as parameter_tree_module
from GPy.core.parameterization.parameter_tree import ParameterTree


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


def test_flatten_matches_optimizer_array_for_exact_gp():
    m = _gp()
    m.optimizer_array = np.random.RandomState(3).randn(m.optimizer_array.size)
    assert _same_bits(ParameterTree.from_model(m).flatten(), m.optimizer_array)


def test_flatten_matches_optimizer_array_for_sparse_gp():
    m = _sparse()
    m.optimizer_array = np.random.RandomState(4).randn(m.optimizer_array.size)
    assert _same_bits(ParameterTree.from_model(m).flatten(), m.optimizer_array)


def test_flatten_matches_optimizer_array_for_child_kernel():
    m = _gp()
    assert _same_bits(ParameterTree.from_model(m.kern).flatten(), m.kern.optimizer_array)


def test_flatten_matches_after_optimisation_and_fix_cycle():
    m = _gp()
    m.optimize(max_iters=5)
    assert _same_bits(ParameterTree.from_model(m).flatten(), m.optimizer_array)
    m.kern.rbf.variance.fix()
    assert _same_bits(ParameterTree.from_model(m).flatten(), m.optimizer_array)
    m.kern.rbf.variance.unfix()
    assert _same_bits(ParameterTree.from_model(m).flatten(), m.optimizer_array)


def test_unflatten_inverts_flatten_on_constrained_values():
    m = _gp()
    m.optimizer_array = np.random.RandomState(5).randn(m.optimizer_array.size)
    tree = ParameterTree.from_model(m)
    values = tree.unflatten(tree.flatten())
    for leaf in tree.leaves:
        np.testing.assert_allclose(values[leaf.name].ravel(), leaf.values, rtol=1e-12, atol=1e-14)


def test_unflatten_is_pure_and_checks_length():
    m = _gp()
    before = m.param_array.copy()
    tree = ParameterTree.from_model(m)
    tree.unflatten(tree.flatten() + 0.5)
    assert np.array_equal(m.param_array, before)
    with pytest.raises(ValueError):
        tree.unflatten(np.zeros(tree.flatten().size + 1))


def test_tree_is_a_snapshot_with_read_only_arrays():
    m = _gp()
    tree = ParameterTree.from_model(m)
    frozen = tree.flatten().copy()
    m.kern.rbf.variance = 4.0
    assert _same_bits(tree.flatten(), frozen)
    for leaf in tree.leaves:
        assert not leaf.values.flags.writeable
        assert not leaf.fixed.flags.writeable


def test_leaves_are_in_flat_order_and_names_are_unique():
    m = _gp()
    tree = ParameterTree.from_model(m)
    names = [leaf.name for leaf in tree.leaves]
    assert len(names) == len(set(names))
    assert tree.size == m.param_array.size


def test_alias_to_unknown_name_is_refused():
    m = _gp()
    with pytest.raises(ValueError, match="not a parameter leaf"):
        ParameterTree(ParameterTree.from_model(m).root, aliases={"no.such.name": "rbf.variance"})


def test_tree_follows_fixes_and_optimizer_writes_without_a_version_bump():
    # GP and sparse GP do not call super().parameters_changed, so their
    # _cache_version never moves. The tree must not depend on it.
    m = _gp()
    m.kern.rbf.variance.fix()
    assert _same_bits(m.parameter_tree.flatten(), m.optimizer_array)
    m.kern.rbf.variance.unfix()
    assert _same_bits(m.parameter_tree.flatten(), m.optimizer_array)
    s = _sparse()
    s.optimizer_array = np.random.RandomState(7).randn(s.optimizer_array.size)
    assert _same_bits(s.parameter_tree.flatten(), s.optimizer_array)


def test_check_mode_passes_through_model_changes(monkeypatch):
    monkeypatch.setattr(parameter_tree_module, "CHECK_PARAMETER_TREE", True)
    m = _gp()
    m.optimize(max_iters=3)
    m.kern.rbf.lengthscale = [2.0, 0.5]
    m.likelihood.variance = 0.3
    assert _same_bits(m.parameter_tree.flatten(), m.optimizer_array)


def test_check_mode_detects_a_disagreeing_tree(monkeypatch):
    monkeypatch.setattr(parameter_tree_module, "CHECK_PARAMETER_TREE", True)
    m = _gp()
    monkeypatch.setattr(ParameterTree, "flatten", lambda self, values=None: np.zeros(1))
    with pytest.raises(AssertionError):
        _ = m.optimizer_array


def test_pickle_round_trip_keeps_the_tree_consistent():
    m = _gp()
    m.optimize(max_iters=3)
    loaded = pickle.loads(pickle.dumps(m))
    assert _same_bits(loaded.parameter_tree.flatten(), loaded.optimizer_array)
