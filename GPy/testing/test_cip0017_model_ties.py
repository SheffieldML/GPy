"""Model-level ties: ``tie_to``, ``untie``, group ``fix``/``unfix`` (CIP-0017 Phase 4e).

These tests use only NumPy. The JAX check of the same vectors is in
``test_cip0017_jax_tree.py``.
"""

import json
import pickle

import numpy as np
import pytest

import GPy
from GPy.core.parameterization.transformations import Logexp


def _problem(seed=0, N=15):
    rs = np.random.RandomState(seed)
    X = np.sort(rs.rand(N, 1) * 2.0, axis=0)
    Y = np.sin(3.0 * X) + 0.1 * rs.randn(N, 1)
    return X, Y


def _exact():
    X, Y = _problem()
    m = GPy.models.GPRegression(X, Y)
    m.rbf.variance = 1.2
    m.rbf.lengthscale = 0.8
    m.Gaussian_noise.variance = 0.05
    return m


def _sparse():
    X, Y = _problem()
    m = GPy.models.SparseGPRegression(X, Y, Z=X[::3].copy())
    m.inducing_inputs.fix()
    m.rbf.variance = 1.2
    m.rbf.lengthscale = 0.8
    m.Gaussian_noise.variance = 0.05
    return m


@pytest.fixture(params=["exact", "sparse"])
def model(request):
    return _exact() if request.param == "exact" else _sparse()


def _finite_difference(m, x, eps=1e-6):
    return np.array([(m._objective(x + eps * e) - m._objective(x - eps * e)) / (2 * eps) for e in np.eye(len(x))])


def test_tie_shares_one_optimiser_entry_and_copies_the_owner_value(model):
    size_before = model.optimizer_array.size
    model.tie_to("Gaussian_noise.variance", "rbf.variance")
    assert model.optimizer_array.size == size_before - 1
    assert model.Gaussian_noise.variance.values == pytest.approx(model.rbf.variance.values)


def test_tied_gradient_matches_finite_differences(model):
    model.tie_to("Gaussian_noise.variance", "rbf.variance")
    x = model.optimizer_array.copy()
    _, grad = model._objective_grads(x)
    np.testing.assert_allclose(grad, _finite_difference(model, x), rtol=1e-5, atol=1e-7)


def test_tied_model_optimises_with_equal_values(model):
    model.tie_to("Gaussian_noise.variance", "rbf.variance")
    before = model.log_likelihood()
    model.optimize(messages=False)
    assert model.Gaussian_noise.variance.values == pytest.approx(model.rbf.variance.values)
    assert model.log_likelihood() > before


def test_untie_restores_the_full_vector_and_keeps_values(model):
    full = model.optimizer_array.size
    model.tie_to("Gaussian_noise.variance", "rbf.variance")
    value = model.rbf.variance.values.copy()
    model.untie("Gaussian_noise.variance")
    assert model.optimizer_array.size == full
    assert model.rbf.variance.values == pytest.approx(value)
    assert model.Gaussian_noise.variance.values == pytest.approx(value)


def test_fixing_a_tied_parameter_fixes_the_group(model):
    model.tie_to("Gaussian_noise.variance", "rbf.variance")
    model.fix("rbf.variance")
    assert model.rbf.variance.is_fixed and model.Gaussian_noise.variance.is_fixed
    model.unfix("rbf.variance")
    assert not model.rbf.variance.is_fixed and not model.Gaussian_noise.variance.is_fixed


def test_fix_without_a_name_still_fixes_the_model(model):
    model.tie_to("Gaussian_noise.variance", "rbf.variance")
    model.fix()
    assert model.optimizer_array.size == 0


def test_prior_on_a_tied_group_is_counted_once(model):
    prior = GPy.priors.Gamma(2.0, 1.0)
    model.rbf.variance.set_prior(prior)
    model.Gaussian_noise.variance.set_prior(GPy.priors.Gamma(2.0, 1.0))
    # Give both the same value first, so the untied baseline is at the tied point.
    model.Gaussian_noise.variance = model.rbf.variance.values.copy()
    untied_value = model.log_prior()
    model.tie_to("Gaussian_noise.variance", "rbf.variance")
    v = model.rbf.variance.values[0]
    one_copy = prior.lnpdf(v) + Logexp().log_jacobian(v)
    assert untied_value - model.log_prior() == pytest.approx(one_copy)


def test_tie_with_mismatched_shape_is_refused():
    m = _sparse()
    with pytest.raises(ValueError, match="shapes differ"):
        m.tie_to("inducing_inputs", "rbf.variance")


def test_tie_to_unknown_name_is_refused(model):
    with pytest.raises(ValueError, match="not a parameter leaf"):
        model.tie_to("rbf.no_such_parameter", "rbf.variance")


def test_tied_model_round_trips_through_json(model):
    # to_dict does not yet save fixed flags, so restore the inducing-input fix on the
    # reloaded model before comparing optimiser vectors (see the note in the summary).
    model.tie_to("Gaussian_noise.variance", "rbf.variance")
    saved = json.loads(json.dumps(model.to_dict()))
    prefix = model.hierarchy_name()
    assert saved["tied_parameters"] == {prefix + ".Gaussian_noise.variance": prefix + ".rbf.variance"}
    loaded = GPy.core.model.Model.from_dict(saved)
    if hasattr(model, "inducing_inputs") and model.inducing_inputs.is_fixed:
        loaded.inducing_inputs.fix()
    assert loaded.__dict__["_tie_aliases_"] == model.__dict__["_tie_aliases_"]
    assert loaded.optimizer_array.size == model.optimizer_array.size
    assert loaded.log_likelihood() == pytest.approx(model.log_likelihood(), rel=1e-12)
    x = model.optimizer_array.copy()
    np.testing.assert_allclose(loaded._objective_grads(x)[1], model._objective_grads(x)[1], rtol=1e-12)
    assert loaded.Gaussian_noise.variance.values == pytest.approx(loaded.rbf.variance.values)


def test_untied_model_saves_without_tie_entry(model):
    assert "tied_parameters" not in model.to_dict()


def test_unlinking_a_tied_component_is_refused():
    m = _sparse()
    m.tie_to("Gaussian_noise.variance", "rbf.variance")
    with pytest.raises(ValueError, match="untie"):
        m.unlink_parameter(m.rbf)
    m.untie("Gaussian_noise.variance")
    m.unlink_parameter(m.Gaussian_noise)  # allowed once untied


def test_ties_survive_pickling():
    m = _sparse()
    m.tie_to("Gaussian_noise.variance", "rbf.variance")
    clone = pickle.loads(pickle.dumps(m))
    assert clone.optimizer_array.size == m.optimizer_array.size
    assert clone.Gaussian_noise.variance.values == pytest.approx(clone.rbf.variance.values)
