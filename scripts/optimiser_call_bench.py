"""Time one optimiser call (objective and gradient) with and without the parameter tree.

CIP-0017 Phase 4a is judged against this benchmark: the tree-based optimiser call
must be within 2% of paramz's (decided 2026-11-29). Run from a checkout root::

    python scripts/optimiser_call_bench.py

Method. The variants run in interleaved rounds, so slow drift in the machine
affects all of them alike. Each round times ``calls`` consecutive calls per
variant with the garbage collector disabled. The overhead of a variant is the
median, over rounds, of its time divided by the paramz time measured in the same
round. The spread is the interquartile range of those ratios, so a result is
only meaningful when the spread is well below the bar.

Variants, each one optimiser call at the point ``x``:

* ``paramz``: one optimiser call with paramz's own ``_transform_gradients``
  (the baseline the bar is measured against).
* ``held``: ``m._objective_grads(x)``, the optimiser's path now: the root's held
  tree transforms the gradient, reading the live values.
* ``fresh``: as ``held``, but the tree is rebuilt from the model on every call
  (the Phase 2 routing, kept as the cost of not holding the tree).
"""

from __future__ import annotations

import gc
import statistics
import time

import numpy as np

import GPy
from GPy.core.parameterization.parameter_tree import ParameterTree, _PARAMZ_TRANSFORM_GRADIENTS


def _gp_model(seed=0, n=30):
    rng = np.random.RandomState(seed)
    X = rng.rand(n, 2)
    Y = np.sin(X[:, :1]) + 0.1 * rng.randn(n, 1)
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(2, ARD=True) + GPy.kern.White(2))
    m.kern.rbf.lengthscale.constrain_bounded(0.1, 5.0)
    m.kern.white.variance.fix()
    m.likelihood.variance.constrain_positive()
    m.kern.rbf.variance.set_prior(GPy.priors.Gamma(1.0, 1.0))
    return m


def _sparse_model(seed=1, n=200, M=10):
    rng = np.random.RandomState(seed)
    X = rng.rand(n, 2)
    Y = np.sin(X[:, :1]) + 0.1 * rng.randn(n, 1)
    m = GPy.models.SparseGPRegression(X, Y, num_inducing=M)
    m.inducing_inputs.fix()
    return m


def _variants(m):
    x = m.optimizer_array.copy()
    buf = np.empty(m.param_array.size)

    def paramz():
        m.optimizer_array = x
        m.objective_function()
        # paramz's transform works in place, so the gradient is copied first.
        np.copyto(buf, m.objective_function_gradients())
        _PARAMZ_TRANSFORM_GRADIENTS(m, buf)

    def held_call():
        m._objective_grads(x)

    def fresh_call():
        m.optimizer_array = x
        m.objective_function()
        ParameterTree.from_model(m).transform_gradients(m.objective_function_gradients(), values=m.param_array)

    return {"paramz": paramz, "held": held_call, "fresh": fresh_call}


def measure(m, calls=200, rounds=25):
    variants = _variants(m)
    for fn in variants.values():  # warm up
        for _ in range(20):
            fn()
    times = {name: [] for name in variants}
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(rounds):
            for name, fn in variants.items():
                start = time.perf_counter_ns()
                for _ in range(calls):
                    fn()
                times[name].append((time.perf_counter_ns() - start) / calls / 1e3)  # microseconds
    finally:
        if gc_was_enabled:
            gc.enable()
    return times


def summarise(times):
    ratios = {
        name: [t / p for t, p in zip(times[name], times["paramz"], strict=True)] for name in times if name != "paramz"
    }
    print(f"  paramz median: {statistics.median(times['paramz']):8.1f} us per call")
    for name, values in ratios.items():
        q = statistics.quantiles(values, n=4)
        print(
            f"  {name:6s} overhead: {100 * (statistics.median(values) - 1):+6.2f}%  "
            f"(IQR {100 * (q[0] - 1):+6.2f}% to {100 * (q[2] - 1):+6.2f}%)"
        )


def transform_cost(m, rounds=25, calls=500):
    """Time only the gradient transform, paramz's against the held tree's.

    Whole-call timings are dominated by the optimiser write (which recomputes the
    model) and drift by about 10% to 50% between runs on the development machine.
    The transform is the part the tree changes, so its cost is timed alone, and
    the minimum over rounds is reported (the least-disturbed estimate). The
    overhead is the added transform time divided by paramz's median whole call.
    """
    held = m._held_parameter_tree()
    x = m.optimizer_array.copy()
    m.optimizer_array = x
    m.objective_function()
    g = m.objective_function_gradients().copy()
    buf = np.empty_like(g)
    paramz_t, held_t = [], []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(rounds):
            start = time.perf_counter_ns()
            for _ in range(calls):
                np.copyto(buf, g)
                _PARAMZ_TRANSFORM_GRADIENTS(m, buf)
            paramz_t.append((time.perf_counter_ns() - start) / calls / 1e3)
            start = time.perf_counter_ns()
            for _ in range(calls):
                held.transform_gradients(g, values=m.param_array)
            held_t.append((time.perf_counter_ns() - start) / calls / 1e3)
    finally:
        if gc_was_enabled:
            gc.enable()
    return min(paramz_t), min(held_t)


def main():
    for label, make in [
        ("30-point GP (RBF + White, 4 parameters)", _gp_model),
        ("200-point sparse GP (10 inducing points)", _sparse_model),
    ]:
        print(label)
        m = make()
        times = measure(m)
        summarise(times)
        pz, ht = transform_cost(m)
        added = ht - pz
        budget = statistics.median(times["paramz"])
        print(f"  transform alone (min): paramz {pz:6.1f} us, held tree {ht:6.1f} us")
        print(f"  added transform cost: {added:+6.1f} us = {100 * added / budget:+6.2f}% of paramz call")


if __name__ == "__main__":
    main()
