"""Values set while updates are off must survive switching updates back on.

Backlog bug 2027-01-01_update-model-off-loses-values.
"""

import numpy as np
import pytest

import GPy


def _data():
    rng = np.random.RandomState(0)
    X = rng.uniform(size=(20, 2))
    return X, np.sin(3 * X[:, :1]) + 0.1 * rng.normal(size=(20, 1))


def _kernel():
    return GPy.kern.RBF(2, ARD=True) + GPy.kern.Bias(2)


def _gp():
    return GPy.models.GPRegression(*_data(), _kernel())


def _sparse():
    X, Y = _data()
    return GPy.models.SparseGPRegression(X, Y, _kernel(), Z=X[:5].copy())


def _bgplvm():
    X, Y = _data()
    Y = np.hstack([Y, Y**2, X])
    return GPy.models.BayesianGPLVM(
        Y, 2, X=X.copy(), X_variance=np.full(X.shape, 0.1), kernel=_kernel(), Z=X[:5].copy()
    )


def _tp():
    return GPy.models.TPRegression(*_data(), _kernel())


def _assert_consistent(m):
    """The leaves, ``param_array`` and the objective all describe one model."""
    leaves = np.hstack([p.values.ravel() for p in m.flattened_parameters])
    np.testing.assert_array_equal(leaves, m.param_array)
    fresh = m.copy()
    fresh.update_model(False)
    fresh.update_model(True)
    np.testing.assert_allclose(m.log_likelihood(), fresh.log_likelihood())


def _check_same_as_updates_on(make, change):
    """``change`` gives the same model whether updates are on or off."""
    expected = make()
    change(expected)
    m = make()
    m.update_model(False)
    change(m)
    before = m.param_array.copy()
    np.testing.assert_array_equal(before, expected.param_array)
    m.update_model(True)
    np.testing.assert_array_equal(m.param_array, before)
    np.testing.assert_allclose(m.log_likelihood(), expected.log_likelihood())
    np.testing.assert_allclose(m.gradient, expected.gradient)
    np.testing.assert_allclose(m.optimizer_array, expected.optimizer_array)
    _assert_consistent(m)
    return m


@pytest.mark.parametrize("make", [_gp, _sparse, _bgplvm])
def test_noise_and_nested_kernel(make):
    def change(m):
        m.likelihood.variance = 0.05
        m.kern.rbf.lengthscale[:] = [0.5, 2.0]
        m.kern.bias.variance *= 3.0

    m = _check_same_as_updates_on(make, change)
    assert m.likelihood.variance == 0.05
    np.testing.assert_array_equal(m.kern.rbf.lengthscale, [0.5, 2.0])
    assert m.kern.bias.variance == 3.0


def test_inducing_inputs_and_latent_variables():
    def change(m):
        m.Z[1] = [0.3, 0.4]
        m.X.mean[2, 1] = 0.7
        m.X.variance[:] = 0.2

    _check_same_as_updates_on(_bgplvm, change)


def test_slices_and_views():
    def change(m):
        m.kern.rbf.lengthscale[1:] = 2.0
        view = m.kern.rbf.lengthscale[:1]
        view[:] = 3.0

    m = _check_same_as_updates_on(_gp, change)
    np.testing.assert_array_equal(m.kern.rbf.lengthscale, [3.0, 2.0])


def test_constraints():
    def change(m):
        m.kern.rbf.lengthscale = 0.5
        m.kern.constrain_bounded(0.01, 10.0, warning=False)
        m.likelihood.variance = 0.05
        m.likelihood.variance.constrain_positive(warning=False)

    _check_same_as_updates_on(_gp, change)


@pytest.mark.parametrize("fixed", ["kern", "kern.rbf", "kern.rbf.lengthscale"])
def test_fixed_before(fixed):
    """Switching updates on skips fixed parts, so their new values need care."""

    def change(m):
        m.kern.rbf.lengthscale = 0.3

    def make():
        m = _gp()
        part = m
        for name in fixed.split("."):
            part = getattr(part, name)
        part.fix()
        m.log_likelihood()
        return m

    _check_same_as_updates_on(make, change)


def test_fix_to_value():
    def change(m):
        m.likelihood.variance.fix(0.05)

    _check_same_as_updates_on(_gp, change)


def test_all_values_then_part_of_one():
    def change(m):
        m[:] = [1.5, 2.0, 3.0, 4.0, 0.5]
        m.kern.rbf.lengthscale[1] = 9.0

    m = _check_same_as_updates_on(_gp, change)
    np.testing.assert_array_equal(m.param_array, [1.5, 2.0, 9.0, 4.0, 0.5])


def test_part_of_one_then_regular_expression():
    def change(m):
        m.kern.rbf.lengthscale[1] = 9.0
        m[".*variance"] = 2.0

    m = _check_same_as_updates_on(_gp, change)
    np.testing.assert_array_equal(m.param_array, [2.0, 1.0, 9.0, 2.0, 2.0])


def test_all_values_with_fixed_kernel():
    m = _gp()
    m.kern.fix()
    m.update_model(False)
    m[:] = [1.5, 2.0, 3.0, 4.0, 0.5]
    m.update_model(True)
    np.testing.assert_array_equal(m.kern.rbf.lengthscale, [2.0, 3.0])
    _assert_consistent(m)


def test_optimizer_array_is_current_while_off():
    m = _gp()
    _ = m.optimizer_array  # fill the cached copy
    m.update_model(False)
    m.kern.rbf.lengthscale = 0.3
    values = m.optimizer_array.copy()
    m.optimizer_array = values
    np.testing.assert_allclose(m.kern.rbf.lengthscale, 0.3)
    m.update_model(True)
    np.testing.assert_allclose(m.kern.rbf.lengthscale, 0.3)


def test_optimize_starts_from_the_new_values():
    expected, m = _gp(), _gp()
    m.update_model(False)
    for model in (expected, m):
        model.kern.rbf.lengthscale = 0.3
        model.optimize(max_iters=1)
    np.testing.assert_allclose(m.param_array, expected.param_array)


@pytest.mark.parametrize("make", [_gp, _sparse, _tp])
def test_set_xy_keeps_values(make):
    X, Y = _data()
    m = make()
    m.update_model(False)
    m.kern.rbf.lengthscale = 0.3
    m.set_XY(X[:15], Y[:15])
    m.update_model(True)
    np.testing.assert_array_equal(m.kern.rbf.lengthscale, 0.3)
    _assert_consistent(m)


@pytest.mark.parametrize("trigger_update", [True, False])
def test_set_z_keeps_values(trigger_update):
    m = _sparse()
    Z = m.Z.values[:3] + 0.1
    m.update_model(False)
    m.kern.rbf.lengthscale = 0.3
    m.set_Z(Z, trigger_update=trigger_update)
    m.update_model(True)
    np.testing.assert_array_equal(m.kern.rbf.lengthscale, 0.3)
    np.testing.assert_array_equal(m.Z, Z)
    _assert_consistent(m)


def test_multioutput_set_xy_keeps_values():
    X, Y = _data()
    m = GPy.models.MultioutputGP([X, X], [Y, Y], [GPy.kern.RBF(2)] * 2, [GPy.likelihoods.Gaussian()] * 2)
    leaf = m.kern.flattened_parameters[0]
    m.update_model(False)
    leaf[:] = 0.3
    m.set_XY([X[:9], X[:9]], [Y[:9], Y[:9]])
    np.testing.assert_array_equal(leaf, 0.3)
    _assert_consistent(m)


def test_kernel_on_its_own():
    k = _kernel()
    k.update_model(False)
    k.rbf.lengthscale = 0.3
    k.update_model(True)
    np.testing.assert_array_equal(k.param_array, [1.0, 0.3, 0.3, 1.0])


def test_uninitialized_model_keeps_leaf_values():
    X, Y = _data()
    with pytest.warns(RuntimeWarning, match="initialize"):
        m = GPy.models.GPRegression(X, Y, _kernel(), noise_var=0.2, initialize=False)
    m.update_model(False)
    m.kern.rbf.lengthscale = 0.3
    m.initialize_parameter()
    m.update_model(True)
    np.testing.assert_array_equal(m.param_array, [1.0, 0.3, 0.3, 1.0, 0.2])


def test_observers_are_not_called_while_off():
    m = _gp()
    calls = []

    class Observer:
        pass

    observer = Observer()
    m.add_observer(observer, lambda me, which=None: calls.append(me))
    m.kern.rbf.lengthscale.add_observer(observer, lambda me, which=None: calls.append(me))
    m.update_model(False)
    m.kern.rbf.lengthscale = 0.3
    m[:] = m.param_array * 2
    assert calls == []
    m.update_model(True)
    assert len(calls) == 2


def test_changing_a_copy_leaves_the_model_alone():
    m = _gp()
    m.update_model(False)
    lengthscale = m.kern.rbf.lengthscale.copy()
    lengthscale[:] = 7.0
    other = m.copy()
    other.kern.rbf.lengthscale = 5.0
    m.update_model(True)
    other.update_model(True)
    np.testing.assert_array_equal(m.kern.rbf.lengthscale, 1.0)
    np.testing.assert_array_equal(other.kern.rbf.lengthscale, 5.0)
