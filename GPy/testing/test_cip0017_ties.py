# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

"""CIP-0017 Phase 3b: parameter ties on the immutable tree (closes CIP-0002)."""

import pickle

import numpy as np
import pytest

import GPy
from GPy.core.parameterization.parameter_tree import ParameterTree

VARIANCE = 0.7
FD_STEP = 1e-6


def _same_bits(a, b):
    return np.asarray(a).tobytes() == np.asarray(b).tobytes()


def _data(seed, n=30):
    rng = np.random.RandomState(seed)
    X = rng.rand(n, 2)
    Y = np.sin(X[:, :1]) + 0.1 * rng.randn(n, 1)
    return X, Y


def _gp(seed=0):
    X, Y = _data(seed)
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(2, ARD=True))
    m.kern.variance.constrain_positive()
    m.likelihood.variance.constrain_positive()
    return m


def _sparse(seed=1):
    X, Y = _data(seed, n=40)
    # By default the inducing inputs are random rows of X. Some choices make K(Z, Z) badly conditioned, and then
    # rounding in the objective is larger than the tolerance of the finite differences.
    m = GPy.models.SparseGPRegression(X, Y, Z=X[:6].copy())
    m.kern.variance.constrain_positive()
    m.likelihood.variance.constrain_positive()
    return m


def _leaf_name(tree, suffix):
    matches = [leaf.name for leaf in tree.leaves if leaf.name.endswith(suffix)]
    assert len(matches) == 1, matches
    return matches[0]


def _tied(m):
    """The tree of ``m`` with the noise variance tied to the kernel variance."""
    tree = ParameterTree.from_model(m)
    return tree.tie_to(_leaf_name(tree, "Gaussian_noise.variance"), _leaf_name(tree, "rbf.variance"))


def _set_model(m, tree, vector):
    """Write the constrained values that ``vector`` denotes into the model, by hierarchy name."""
    values = tree.unflatten(vector)
    for param in m.flattened_parameters:
        param[:] = values[param.hierarchy_name()].reshape(param.shape)


def _objective(m, tree, vector):
    _set_model(m, tree, vector)
    return m.objective_function()


def _finite_difference(m, tree, vector):
    grad = np.zeros(vector.size)
    for i in range(vector.size):
        step = np.zeros(vector.size)
        step[i] = FD_STEP
        grad[i] = (_objective(m, tree, vector + step) - _objective(m, tree, vector - step)) / (2 * FD_STEP)
    return grad


def _analytic_gradient(m, tree, vector):
    """Chain rule on the tree, at the point ``vector`` denotes."""
    _set_model(m, tree, vector)
    tied_at_point = ParameterTree.from_model(m)
    tied_at_point = tied_at_point.tie_to(
        _leaf_name(tied_at_point, "Gaussian_noise.variance"), _leaf_name(tied_at_point, "rbf.variance")
    )
    return tied_at_point.transform_gradients(m.objective_function_gradients())


@pytest.mark.parametrize("make_model", [_gp, _sparse])
def test_tied_optimiser_vector_has_one_entry_per_group(make_model):
    m = make_model()
    untied = ParameterTree.from_model(m)
    tied = _tied(m)
    assert tied.flatten().size == untied.flatten().size - 1
    assert len(tied.aliases) == 1


@pytest.mark.parametrize("make_model", [_gp, _sparse])
def test_tied_gradient_matches_finite_differences(make_model):
    m = make_model()
    tree = _tied(m)
    vector = tree.flatten() + 0.1 * np.random.RandomState(3).randn(tree.flatten().size)
    analytic = _analytic_gradient(m, tree, vector)
    numeric = _finite_difference(m, tree, vector)
    assert analytic.shape == numeric.shape == vector.shape
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-6)


def test_tied_members_share_the_owner_value_after_unflatten():
    m = _gp()
    tree = _tied(m)
    values = tree.unflatten(tree.flatten() + 0.2)
    noise = values[_leaf_name(tree, "Gaussian_noise.variance")]
    kernel = values[_leaf_name(tree, "rbf.variance")]
    assert _same_bits(noise, kernel)


def test_tie_then_untie_restores_the_original_tree():
    m = _gp()
    original = ParameterTree.from_model(m)
    member = _leaf_name(original, "Gaussian_noise.variance")
    restored = _tied(m).untie(member)
    assert dict(restored.aliases) == {}
    assert _same_bits(restored.unconstrained(), original.unconstrained())
    assert _same_bits(restored.flatten(), original.flatten())


def test_tied_tree_is_a_new_object_and_the_original_is_unchanged():
    m = _gp()
    original = ParameterTree.from_model(m)
    _tied(m)
    assert dict(original.aliases) == {}


def test_tie_operations_do_not_touch_the_model():
    m = _gp()
    before = m.param_array.copy()
    tree = _tied(m)
    tree.fix(_leaf_name(tree, "rbf.variance"))
    tree.untie(_leaf_name(tree, "Gaussian_noise.variance"))
    assert _same_bits(m.param_array, before)


def test_tying_refuses_shape_mismatch():
    m = _gp()
    tree = ParameterTree.from_model(m)
    with pytest.raises(ValueError, match="the shapes differ"):
        tree.tie_to(_leaf_name(tree, "rbf.lengthscale"), _leaf_name(tree, "rbf.variance"))


def test_tying_refuses_different_transforms():
    m = _gp()
    m.likelihood.variance.constrain_bounded(0.1, 5.0)
    tree = ParameterTree.from_model(m)
    with pytest.raises(ValueError, match="transforms or priors differ"):
        tree.tie_to(_leaf_name(tree, "Gaussian_noise.variance"), _leaf_name(tree, "rbf.variance"))


def test_tying_refuses_different_priors():
    m = _gp()
    m.kern.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    tree = ParameterTree.from_model(m)
    with pytest.raises(ValueError, match="transforms or priors differ"):
        tree.tie_to(_leaf_name(tree, "Gaussian_noise.variance"), _leaf_name(tree, "rbf.variance"))


def test_tying_refuses_non_leaf_names():
    m = _gp()
    tree = ParameterTree.from_model(m)
    with pytest.raises(ValueError, match="not a parameter leaf"):
        tree.tie_to("GP_regression.rbf", _leaf_name(tree, "rbf.variance"))


def test_tying_twice_is_refused():
    tied = _tied(_gp())
    member = _leaf_name(tied, "Gaussian_noise.variance")
    owner = _leaf_name(tied, "rbf.variance")
    with pytest.raises(ValueError, match="already tied together"):
        tied.tie_to(member, owner)


def test_untying_an_owner_with_members_is_refused():
    tree = _tied(_gp())
    with pytest.raises(ValueError, match="target of other ties"):
        tree.untie(_leaf_name(tree, "rbf.variance"))


def test_untying_an_untied_name_is_refused():
    tree = ParameterTree.from_model(_gp())
    with pytest.raises(ValueError, match="not tied to anything"):
        tree.untie(_leaf_name(tree, "rbf.variance"))


def test_alias_cycle_is_refused():
    m = _gp()
    tree = ParameterTree.from_model(m)
    a = _leaf_name(tree, "Gaussian_noise.variance")
    b = _leaf_name(tree, "rbf.variance")
    with pytest.raises(ValueError, match="cycle"):
        ParameterTree(tree.root, {a: b, b: a})


def test_self_alias_is_refused():
    m = _gp()
    tree = ParameterTree.from_model(m)
    a = _leaf_name(tree, "rbf.variance")
    with pytest.raises(ValueError, match="cycle"):
        ParameterTree(tree.root, {a: a})


def test_alias_to_a_non_leaf_is_refused():
    m = _gp()
    tree = ParameterTree.from_model(m)
    with pytest.raises(ValueError, match="not a parameter leaf"):
        ParameterTree(tree.root, {_leaf_name(tree, "rbf.variance"): "GP_regression.rbf"})


def test_fixing_a_group_fixes_every_member():
    tied = _tied(_gp())
    owner = _leaf_name(tied, "rbf.variance")
    member = _leaf_name(tied, "Gaussian_noise.variance")
    fixed = tied.fix(member)
    assert fixed.flatten().size == tied.flatten().size - 1
    assert fixed.unfix(owner).flatten().size == tied.flatten().size
    assert dict(fixed.unfix(owner).aliases) == dict(tied.aliases)


def test_fix_and_unfix_on_indices_respect_the_group():
    tied = _tied(_gp())
    lengthscale = _leaf_name(tied, "rbf.lengthscale")
    fixed = tied.fix(lengthscale, indices=[0])
    assert fixed.flatten().size == tied.flatten().size - 1
    assert _same_bits(fixed.fix(lengthscale, indices=[0]).flatten(), fixed.flatten())
    assert _same_bits(fixed.unfix(lengthscale, indices=[0]).flatten(), tied.flatten())


def test_log_prior_counts_a_tied_prior_once():
    m = _gp()
    m.kern.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    m.likelihood.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    m.kern.variance[:] = VARIANCE
    m.likelihood.variance[:] = VARIANCE
    untied = ParameterTree.from_model(m)
    tied = _tied(m)
    assert tied.log_prior() == pytest.approx(untied.log_prior() / 2.0)


def test_tied_log_prior_gradient_matches_finite_differences():
    m = _gp()
    m.kern.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    m.likelihood.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    m.kern.variance[:] = VARIANCE
    m.likelihood.variance[:] = VARIANCE
    tied = _tied(m)
    vector = tied.flatten()
    analytic = tied.transform_gradients(tied.log_prior_gradient())
    numeric = np.zeros(vector.size)
    for i in range(vector.size):
        step = np.zeros(vector.size)
        step[i] = FD_STEP
        numeric[i] = (tied.log_prior(vector + step) - tied.log_prior(vector - step)) / (2 * FD_STEP)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-6)


def test_pickled_tied_tree_round_trips():
    tied = _tied(_gp())
    copy = pickle.loads(pickle.dumps(tied))
    assert dict(copy.aliases) == dict(tied.aliases)
    assert _same_bits(copy.flatten(), tied.flatten())
    assert _same_bits(copy.unconstrained(), tied.unconstrained())
