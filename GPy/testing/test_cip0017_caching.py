"""CIP-0017 Phase 4c: Cache_this invalidation after parameter changes.

Each cached result is compared with a fresh kernel that has the same parameters,
which has no cache. A cache hit is asserted first, so a test cannot pass by
never caching.
"""

import ast
import pathlib

import numpy as np

import GPy
from GPy.core.parameterization import caching


def _fresh_rbf(kern):
    """An RBF with the same parameters as ``kern`` and an empty cache."""
    return GPy.kern.RBF(
        kern.input_dim,
        variance=float(kern.variance.values[0]),
        lengthscale=np.array(kern.lengthscale.values),
        ARD=True,
    )


def test_caching_module_does_not_import_paramz():
    source = pathlib.Path(caching.__file__).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
        elif isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
    assert "paramz" not in imported


def test_kernel_cache_is_hit_then_invalidated_by_a_lengthscale_change():
    rng = np.random.RandomState(0)
    X = rng.rand(10, 2)
    k = GPy.kern.RBF(2, ARD=True)
    K1 = k.K(X)
    assert k.K(X) is K1  # a hit returns the cached object

    k.lengthscale[0] = 2.0
    K2 = k.K(X)
    np.testing.assert_allclose(K2, _fresh_rbf(k).K(X))
    assert not np.allclose(K1, K2)


def test_kernel_cache_is_invalidated_by_a_variance_change():
    rng = np.random.RandomState(1)
    X = rng.rand(8, 1)
    k = GPy.kern.RBF(1)
    K1 = k.K(X)
    assert k.K(X) is K1
    k.variance = 3.0
    np.testing.assert_allclose(k.K(X), _fresh_rbf(k).K(X))


def test_inducing_input_cache_follows_a_direct_in_place_write():
    # The observer hooks on the Param carry this write. Without them the cached
    # K(Z) would be stale (see the Phase 4c backlog task).
    rng = np.random.RandomState(2)
    X = rng.rand(30, 1)
    Y = np.sin(3 * X) + 0.05 * rng.randn(30, 1)
    Z = rng.rand(5, 1)
    k = GPy.kern.RBF(1)
    m = GPy.models.SparseGPRegression(X, Y, Z=Z.copy(), kernel=k)
    K1 = k.K(m.Z)
    assert k.K(m.Z) is K1

    m.Z[0, 0] = 0.9
    np.testing.assert_allclose(k.K(m.Z), _fresh_rbf(k).K(np.asarray(m.Z)))


def test_inducing_input_cache_follows_an_optimiser_step():
    rng = np.random.RandomState(3)
    X = rng.rand(30, 1)
    Y = np.sin(3 * X) + 0.05 * rng.randn(30, 1)
    k = GPy.kern.RBF(1)
    m = GPy.models.SparseGPRegression(X, Y, Z=rng.rand(5, 1), kernel=k)
    K_before = np.array(k.K(m.Z))
    m.optimize(max_iters=3)
    np.testing.assert_allclose(k.K(m.Z), _fresh_rbf(k).K(np.asarray(m.Z)))
    assert not np.allclose(K_before, k.K(m.Z))
