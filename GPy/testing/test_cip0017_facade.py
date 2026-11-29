"""CIP-0017 Phase 4b (first slice): facade tests for constraints, fixes and priors.

Each documented mutation is applied through the public GPy method. The
parameter tree the model holds afterwards must describe the model: the same
leaves, constraints, fixed masks and priors that paramz reports, and the same
optimiser vector.
"""

import numpy as np
import pytest

import GPy
from GPy.core.parameterization.parameter_tree import ParameterTree


def _model():
    rng = np.random.RandomState(0)
    X = rng.rand(30, 2)
    Y = np.sin(X[:, :1]) + 0.1 * rng.randn(30, 1)
    kern = GPy.kern.RBF(2, ARD=True) + GPy.kern.Matern32(2, ARD=True) + GPy.kern.Bias(2)
    return GPy.models.GPRegression(X, Y, kern)


def _describe(tree):
    """A structural summary of a tree that does not depend on its values."""
    rows = []
    for leaf in tree.leaves:
        transforms = tuple((type(t).__name__, np.asarray(idx).tobytes()) for t, idx in leaf.transforms)
        priors = tuple((type(p).__name__, np.asarray(idx).tobytes()) for p, idx in leaf.priors)
        rows.append((leaf.name, leaf.shape, np.asarray(leaf.fixed).tobytes(), transforms, priors))
    return rows


def _paramz_view(m):
    """The same summary, read from paramz's own state rather than from a tree."""
    rows = []
    for param in m.flattened_parameters:
        fixed = np.zeros(param.size, dtype=bool)
        transforms = []
        priors = []
        for constraint, indices in param.constraints.items():
            indices = np.asarray(indices, dtype=int)
            if isinstance(constraint, str):
                fixed[indices] = True
            else:
                transforms.append((type(constraint).__name__, indices.tobytes()))
        for prior, indices in param.priors.items():
            priors.append((type(prior).__name__, np.asarray(indices, dtype=int).tobytes()))
        rows.append(
            (param.hierarchy_name(), tuple(np.shape(param.values)), fixed.tobytes(), tuple(transforms), tuple(priors))
        )
    return rows


def _assert_facade_matches_model(m):
    held = m._held_parameter_tree()
    assert _describe(held) == _describe(ParameterTree.from_model(m))
    assert held.flatten(values=m.param_array).tobytes() == m.optimizer_array.tobytes()
    assert {row[0]: row[2:] for row in _describe(held)} == {row[0]: row[2:] for row in _paramz_view(m)}


MUTATIONS = {
    "fix_model_variance": lambda m: m.likelihood.variance.fix(),
    "unfix_model_variance": lambda m: (m.likelihood.variance.fix(), m.likelihood.variance.unfix()),
    "fix_kernel_block": lambda m: m.kern.rbf.fix(),
    "constrain_positive_lengthscale": lambda m: m.kern.rbf.lengthscale.constrain_positive(),
    "constrain_negative_lengthscale": lambda m: m.kern.rbf.lengthscale.constrain_negative(),
    "constrain_bounded_variance": lambda m: m.kern.Mat32.variance.constrain_bounded(0.5, 4.0),
    "constrain_fixed_child": lambda m: m.kern.Mat32.variance.constrain_fixed(),
    "unconstrain_child": lambda m: m.kern.Mat32.lengthscale.unconstrain(),
    "unconstrain_positive_model": lambda m: m.likelihood.variance.unconstrain_positive(),
    "unconstrain_bounded_child": lambda m: (
        m.kern.Mat32.variance.constrain_bounded(0.5, 4.0),
        m.kern.Mat32.variance.unconstrain_bounded(0.5, 4.0),
    ),
    "set_prior_child": lambda m: m.kern.rbf.variance.set_prior(GPy.priors.Gamma(1.0, 1.0)),
    "set_prior_model": lambda m: m.likelihood.variance.set_prior(GPy.priors.LogGaussian(0.0, 1.0)),
    "unset_prior_child": lambda m: (
        m.kern.rbf.variance.set_prior(GPy.priors.Gamma(1.0, 1.0)),
        m.kern.rbf.variance.unset_priors(),
    ),
    "set_prior_then_constrain": lambda m: (
        m.kern.rbf.lengthscale.set_prior(GPy.priors.Gamma(2.0, 2.0)),
        m.kern.rbf.lengthscale.constrain_positive(),
    ),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_documented_mutation_leaves_a_facade_that_matches_the_model(name):
    m = _model()
    _assert_facade_matches_model(m)  # before: held and built trees agree
    MUTATIONS[name](m)
    _assert_facade_matches_model(m)  # after: the rebuilt tree describes the model


INDEXED_WRITES = {
    "index_write_child": lambda m: m.kern.Mat32.lengthscale.__setitem__(0, 2.0),
    "slice_write_child": lambda m: m.kern.rbf.variance.__setitem__(slice(None), 3.0),
    "mask_write_fixed": lambda m: (
        m.kern.rbf.lengthscale.fix(),
        m.kern.rbf.lengthscale.__setitem__(np.array([True, False]), 0.7),
    ),
    "regex_write_model": lambda m: m.__setitem__(".*variance", 3.0),
    "index_write_then_constrain": lambda m: (
        m.likelihood.variance.__setitem__(0, 0.5),
        m.likelihood.variance.constrain_positive(),
    ),
}


@pytest.mark.parametrize("name", sorted(INDEXED_WRITES))
def test_indexed_write_leaves_a_facade_that_matches_the_model(name):
    m = _model()
    _assert_facade_matches_model(m)
    INDEXED_WRITES[name](m)
    _assert_facade_matches_model(m)


@pytest.mark.parametrize("name", sorted(INDEXED_WRITES))
def test_indexed_write_gives_the_optimiser_gradient_of_the_new_values(name):
    m = _model()
    INDEXED_WRITES[name](m)
    x = m.optimizer_array.copy()
    _, analytic = m._objective_grads(x)
    numeric = np.zeros_like(x)
    eps = 1e-6
    for i in range(x.size):
        step = np.zeros_like(x)
        step[i] = eps
        numeric[i] = (m._objective(x + step) - m._objective(x - step)) / (2 * eps)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-6)


def test_held_tree_reads_live_values_after_an_indexed_write():
    # The held tree keeps its structure across value writes; its stored values
    # are a snapshot, so the optimiser vector must come from the live values.
    m = _model()
    held = m._held_parameter_tree()
    m.kern.Mat32.lengthscale.__setitem__(0, 2.0)
    assert m._held_parameter_tree() is held
    fresh = ParameterTree.from_model(m)
    assert held.flatten(values=m.param_array).tobytes() == fresh.flatten().tobytes()


def test_mutations_keep_the_optimiser_vector_length_in_step_with_the_tree():
    m = _model()
    m.kern.rbf.variance.fix()
    m.kern.Mat32.lengthscale.constrain_bounded(0.1, 5.0)
    held = m._held_parameter_tree()
    assert held.flatten().size == m.optimizer_array.size
    assert held.size == m.param_array.size
