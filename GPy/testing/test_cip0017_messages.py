"""CIP-0017 Phase 4d: ``optimize(messages=True)`` reports through a callback, not an observer.

The report runs after each evaluation the optimiser makes, so the row it prints
describes the point that was just evaluated.
"""

from unittest import mock

import numpy as np

import GPy
from GPy.inference.optimization.verbose_optimization import VerboseOptimization


def _toy_gp():
    rng = np.random.RandomState(0)
    X = rng.uniform(-3, 3, (30, 1))
    Y = np.sin(X) + 0.05 * rng.randn(30, 1)
    m = GPy.models.GPRegression(X, Y)
    m.kern.lengthscale = 0.5
    return m


def test_verbose_optimization_does_not_register_an_observer():
    m = _toy_gp()
    with mock.patch.object(m, "add_observer", side_effect=AssertionError("observer registered")):
        m.optimize("lbfgsb", messages=True, max_iters=3, ipython_notebook=False)
    assert m.optimization_runs[-1].status is not None


def test_messages_false_wraps_nothing_and_still_optimises():
    m = _toy_gp()
    before = m.log_likelihood()
    with mock.patch.object(VerboseOptimization, "reporting", side_effect=AssertionError("wrapped")):
        m.optimize("lbfgsb", messages=False, max_iters=20)
    assert m.log_likelihood() > before


def test_report_follows_each_evaluation_and_matches_the_objective():
    m = _toy_gp()
    progress = VerboseOptimization(
        m, GPy.inference.optimization.get_optimizer("lbfgsb")(max_iters=5), 5, verbose=True, ipython_notebook=False
    )
    wrapped = progress.reporting(m._objective)
    x = m.optimizer_array.copy()
    with progress:
        for expected_iteration, shift in ((1, 0.0), (2, 0.05)):
            wrapped(x + shift)
            # The report ran after this evaluation: one more row, and fnow is the objective at that point.
            assert progress.iteration == expected_iteration
            np.testing.assert_allclose(progress.fnow, m.objective_function())


def test_subclass_parameters_changed_still_runs_during_messages_optimise():
    class Counting(GPy.models.GPRegression):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def parameters_changed(self):
            self.calls += 1
            super().parameters_changed()

    rng = np.random.RandomState(1)
    X = rng.uniform(-3, 3, (20, 1))
    Y = np.sin(X) + 0.05 * rng.randn(20, 1)
    m = Counting(X, Y)
    m.calls = 0
    m.optimize("lbfgsb", messages=True, max_iters=5, ipython_notebook=False)
    assert m.calls > 0
