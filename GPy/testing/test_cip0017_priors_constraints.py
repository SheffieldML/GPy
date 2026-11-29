# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

"""CIP-0017 Phase 3: constraints and priors as pure functions of the unconstrained array.

Also covers backlog bug ``set-prior-overwrites-transform``.
"""

import logging

import numpy as np
import pytest

import GPy
from GPy.core.parameterization.transformations import (
    Exponent,
    Logexp,
    Logistic,
    NegativeExponent,
    NegativeLogexp,
    Square,
)

POSITIVE_TRANSFORMS = [Logexp(), Exponent(), Square()]
NEGATIVE_TRANSFORMS = [NegativeLogexp(), NegativeExponent()]
ALL_TRANSFORMS = POSITIVE_TRANSFORMS + NEGATIVE_TRANSFORMS + [Logistic(0.1, 5.0)]


def _ids(transformations):
    return [type(t).__name__ for t in transformations]


def _kinds(param):
    """Map each constraint kind to its indices, with ``fixed`` under its own key."""
    out = {}
    for constraint, indices in param.constraints.items():
        key = "fixed" if isinstance(constraint, str) else type(constraint)
        out[key] = np.asarray(indices).tolist()
    return out


def _constrained(tree, vector):
    """All constrained values in leaf order, fixed entries included."""
    return np.concatenate([value.ravel() for value in tree.unflatten(vector).values()])


@pytest.mark.parametrize("transformation", ALL_TRANSFORMS, ids=_ids(ALL_TRANSFORMS))
def test_gradfactor_is_the_derivative_of_each_transform(transformation):
    rng = np.random.RandomState(0)
    u = rng.uniform(0.2, 1.5, size=6)
    theta = transformation.f(u)
    h = 1e-6
    numerical = (transformation.f(u + h) - transformation.f(u - h)) / (2 * h)
    np.testing.assert_allclose(transformation.gradfactor(theta, np.ones_like(theta)), numerical, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("transformation", ALL_TRANSFORMS, ids=_ids(ALL_TRANSFORMS))
def test_chain_rule_matches_finite_differences_per_constraint_type(transformation):
    rng = np.random.RandomState(1)
    k = GPy.kern.RBF(2, ARD=True)
    k.lengthscale.unconstrain()
    k.lengthscale.constrain(transformation)
    k.lengthscale[0:1].fix()  # a fixed entry must be dropped from the optimiser vector
    k.optimizer_array = rng.uniform(0.2, 1.0, size=k.parameter_tree.flatten().size)

    tree = k.parameter_tree
    u = tree.flatten()
    g = rng.randn(tree.size)  # gradient in constrained space, fixed entries included

    h = 1e-6
    numerical = np.empty(u.size)
    for i in range(u.size):
        up, dn = u.copy(), u.copy()
        up[i] += h
        dn[i] -= h
        numerical[i] = g @ (_constrained(tree, up) - _constrained(tree, dn)) / (2 * h)
    np.testing.assert_allclose(tree.transform_gradients(g), numerical, rtol=1e-5, atol=1e-8)


def test_negative_exponent_inverts_and_has_a_finite_log_jacobian():
    # Regression for backlog bug negative-exponent-sign-error.
    u = np.array([-0.5, 0.3, 1.2])
    transformation = NegativeExponent()
    f = transformation.f(u)
    np.testing.assert_allclose(transformation.finv(f), u, rtol=1e-12, atol=1e-12)
    assert np.all(np.isfinite(transformation.log_jacobian(f)))
    np.testing.assert_allclose(transformation.log_jacobian(f), np.log(-f), rtol=1e-12)


@pytest.mark.parametrize("transformation", POSITIVE_TRANSFORMS, ids=_ids(POSITIVE_TRANSFORMS))
def test_log_prior_and_gradient_match_paramz_for_positive_transforms(transformation):
    rng = np.random.RandomState(2)
    k = GPy.kern.RBF(2, ARD=True)
    k.lengthscale.unconstrain()
    k.lengthscale.constrain(transformation)
    k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
    k.optimizer_array = rng.uniform(0.3, 1.2, size=k.parameter_tree.flatten().size)

    tree = k.parameter_tree
    assert tree.log_prior() == pytest.approx(k.log_prior(), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(tree.log_prior_gradient(), k._log_prior_gradients(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("transformation", NEGATIVE_TRANSFORMS, ids=_ids(NEGATIVE_TRANSFORMS))
def test_log_prior_and_gradient_match_paramz_for_negative_transforms(transformation):
    rng = np.random.RandomState(3)
    k = GPy.kern.RBF(2, ARD=True)
    k.lengthscale.unconstrain()
    k.lengthscale.constrain(transformation)
    k.lengthscale.set_prior(GPy.priors.Uniform(-3.0, -0.5), warning=False)
    k.optimizer_array = rng.uniform(0.2, 1.0, size=k.parameter_tree.flatten().size)

    tree = k.parameter_tree
    assert tree.log_prior() == pytest.approx(k.log_prior(), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(tree.log_prior_gradient(), k._log_prior_gradients(), rtol=1e-12, atol=1e-12)


def test_log_prior_is_a_pure_function_of_the_unconstrained_vector():
    rng = np.random.RandomState(4)
    X = rng.rand(30, 2)
    Y = np.sin(X[:, :1]) + 0.1 * rng.randn(30, 1)
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(2, ARD=True) + GPy.kern.White(2))
    m.kern.white.variance.fix()
    m.kern.rbf.lengthscale.constrain_bounded(0.1, 5.0, warning=False)
    m.kern.rbf.variance.set_prior(GPy.priors.Gamma(1.0, 1.0), warning=False)
    m.likelihood.variance.set_prior(GPy.priors.LogGaussian(0.0, 1.0), warning=False)

    tree = m.parameter_tree
    before = tree.log_prior()
    other = rng.randn(tree.flatten().size)
    value = tree.log_prior(other)
    grad = tree.log_prior_gradient(other)

    assert tree.log_prior() == before  # the tree is unchanged
    m.optimizer_array = other
    assert value == pytest.approx(m.log_prior(), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(grad, m._log_prior_gradients(), rtol=1e-12, atol=1e-12)


def test_log_prior_is_zero_without_priors():
    k = GPy.kern.RBF(1)
    assert k.parameter_tree.log_prior() == 0.0
    np.testing.assert_array_equal(k.parameter_tree.log_prior_gradient(), np.zeros(k.size))


def test_real_domain_prior_on_an_unconstrained_parameter_matches_paramz():
    k = GPy.kern.RBF(1)
    k.lengthscale.unconstrain()
    k.lengthscale.set_prior(GPy.priors.Gaussian(0.0, 2.0), warning=False)
    k.lengthscale[:] = 0.7
    assert k.parameter_tree.log_prior() == pytest.approx(k.log_prior(), rel=1e-12)
    np.testing.assert_allclose(k.parameter_tree.log_prior_gradient(), k._log_prior_gradients())


# --- backlog bug: set_prior overwrites compatible transforms ---------------------


def test_exponent_survives_a_positive_prior(caplog):
    k = GPy.kern.RBF(1)
    k.lengthscale.unconstrain()
    k.lengthscale.constrain(Exponent())
    with caplog.at_level(logging.WARNING):
        k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=True)
    assert _kinds(k.lengthscale) == {Exponent: [0]}
    assert "reconstraining" not in caplog.text


def test_exponent_survives_a_positive_prior_in_the_other_order():
    k = GPy.kern.RBF(1)
    k.lengthscale.unconstrain()
    k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
    k.lengthscale.constrain(Exponent())
    assert _kinds(k.lengthscale) == {Exponent: [0]}


def test_exponent_maps_optimiser_values_through_exp():
    k = GPy.kern.RBF(1)
    k.variance.fix()  # leave the lengthscale as the only free parameter
    k.lengthscale.unconstrain()
    k.lengthscale.constrain(Exponent())
    k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
    k.optimizer_array = np.array([0.3])
    assert k.lengthscale.values[0] == pytest.approx(np.exp(0.3), rel=1e-12)


def test_incompatible_transform_still_gets_the_default(caplog):
    k = GPy.kern.RBF(1)
    k.lengthscale.constrain(Logistic(0.1, 5.0))
    k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
    assert _kinds(k.lengthscale) == {Logexp: [0]}


def test_fixed_entry_stays_fixed_when_the_default_is_applied():
    # A negative fixed value: Logexp.initialize would take its absolute value if it were rewritten.
    k = GPy.kern.RBF(2, ARD=True)
    k.lengthscale.unconstrain()
    k.lengthscale[[0]] = -0.5
    k.lengthscale[[0]].fix()
    k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
    assert _kinds(k.lengthscale) == {Logexp: [0, 1], "fixed": [0]}
    assert k.lengthscale.values[0] == -0.5
    # Only the variance and the second lengthscale are free.
    assert k.optimizer_array.size == 2


def test_fixed_entry_stays_fixed_when_an_incompatible_transform_is_replaced():
    k = GPy.kern.RBF(2, ARD=True)
    k.lengthscale.unconstrain()
    k.lengthscale.constrain_bounded(0.1, 5.0, warning=False)
    k.lengthscale[[0]] = 2.0
    k.lengthscale[[0]].fix()
    k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
    assert _kinds(k.lengthscale) == {Logexp: [0, 1], "fixed": [0]}
    assert k.lengthscale.values[0] == 2.0


def test_unconstrained_parameter_still_gets_the_default():
    k = GPy.kern.RBF(1)
    k.lengthscale.unconstrain()
    k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
    assert _kinds(k.lengthscale) == {Logexp: [0]}


def test_fixed_entry_is_not_unfixed_when_the_transform_is_kept():
    k = GPy.kern.RBF(2, ARD=True)
    k.lengthscale.unconstrain()
    k.lengthscale.constrain(Exponent())
    k.lengthscale[0:1].fix()
    k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
    assert _kinds(k.lengthscale) == {Exponent: [0, 1], "fixed": [0]}


def test_mixed_positive_transforms_are_all_kept():
    k = GPy.kern.RBF(2, ARD=True)
    k.lengthscale.unconstrain()
    k.lengthscale[0:1].constrain(Exponent(), warning=False)
    k.lengthscale[1:2].constrain(Logexp(), warning=False)
    k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
    assert _kinds(k.lengthscale) == {Exponent: [0], Logexp: [1]}


def test_negative_transform_is_kept_for_a_negative_prior():
    k = GPy.kern.RBF(1)
    k.lengthscale.unconstrain()
    k.lengthscale.constrain(NegativeExponent())
    k.lengthscale.set_prior(GPy.priors.Uniform(-3.0, -0.5), warning=False)
    assert _kinds(k.lengthscale) == {NegativeExponent: [0]}
