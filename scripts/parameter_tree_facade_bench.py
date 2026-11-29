"""Measure the costs that decide the CIP-0017 mutable facade (Phase 1, decision 2).

Three strategies are compared for one user mutation, such as
``m.kern.rbf.lengthscale[0] = v``:

* ``paramz``: the current behaviour, a write into paramz's ``param_array``
  followed by paramz's notification machinery.
* ``replace``: build a new immutable ``ParameterTree`` from the model after the
  change. This is the cost of the replace strategy, on top of the write.
* ``write_through``: write into the shared flat buffer and bump the cache
  version, so the next tree read rebuilds lazily. The rebuild is not counted
  here; ``flatten`` is measured separately.

The model is the largest sparse test model we found in ``GPy/testing``. Run
from a checkout root::

    python scripts/parameter_tree_facade_bench.py
"""

from __future__ import annotations

import timeit

import numpy as np

import GPy
from GPy.core.parameterization.parameter_tree import ParameterTree


def _sparse_model(N, M, Q, seed=2):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(N, Q))
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(N, 1))
    Z = X[:M].copy()
    kern = GPy.kern.RBF(Q, lengthscale=1.0, ARD=True) + GPy.kern.White(Q, variance=1e-4)
    return GPy.models.SparseGPRegression(X, Y, kernel=kern, Z=Z)


def _time(fn, number, repeat=5):
    return min(timeit.repeat(fn, number=number, repeat=repeat)) / number


def main():
    # Candidates from GPy/testing: test_sparse_linalg (N=40, M=8, Q=2) and
    # the sparse model in test_pep. The largest by parameter count is measured.
    candidates = {
        "sparse_linalg": _sparse_model(40, 8, 2),
        "M=20,Q=4": _sparse_model(200, 20, 4),
    }
    for name, m in candidates.items():
        print(f"model {name}: {m.size} parameters, {m.num_inducing} inducing points")

    for name, m in candidates.items():
        print(f"\n{name}")
        _measure(m)


def _measure(m):
    lengthscale = m.kern.rbf.lengthscale

    def paramz_write():
        lengthscale[0] = 1.5

    def replace_rebuild():
        ParameterTree.from_model(m)

    def write_through():
        m.param_array[0] = 1.5
        m.bump_cache_version()

    def flatten_cached():
        m.parameter_tree.flatten()

    def optimizer_array_read():
        _ = m.optimizer_array

    print("  seconds per call (min of 5 repeats)")
    for label, fn, number in [
        ("paramz write (today)", paramz_write, 2000),
        ("replace: rebuild tree", replace_rebuild, 200),
        ("write-through: buffer + bump", write_through, 20000),
        ("flatten (cached tree)", flatten_cached, 2000),
        ("optimizer_array (paramz)", optimizer_array_read, 20000),
    ]:
        print(f"    {label:32s} {_time(fn, number):.3e}")


if __name__ == "__main__":
    np.set_printoptions(precision=6)
    main()
