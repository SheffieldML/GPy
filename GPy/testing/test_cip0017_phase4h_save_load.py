"""CIP-0017 Phase 4h: save, load, pickle compatibility, to_dict, and HDF5 on GPy."""

import pathlib
import sys
import types

import numpy as np

import GPy
from GPy.core.parameterization.pickleable import _remap_legacy_module

GPY_ROOT = pathlib.Path(GPy.__file__).parent
FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def test_gpy_load_does_not_call_paramz_load():
    source = (GPY_ROOT / "__init__.py").read_text(encoding="utf-8")
    assert "paramz_load" not in source


def test_compat_unpickler_remaps_legacy_paramz_and_vendor_paths():
    assert _remap_legacy_module("paramz.transformations") == "GPy.core.parameterization.transformations"
    assert _remap_legacy_module("paramz.core.observable_array") == "GPy.core.parameterization.observable_array"
    assert (
        _remap_legacy_module("GPy.core.parameterization._paramz.transformations")
        == "GPy.core.parameterization.transformations"
    )
    assert (
        _remap_legacy_module("GPy.core.parameterization._paramz.core.observable_array")
        == "GPy.core.parameterization.observable_array"
    )
    assert _remap_legacy_module("GPy.kern.src.rbf") == "GPy.kern.src.rbf"


def test_1_16_compat_pickle_fixture_loads_via_gpy_load():
    m = GPy.load(str(FIXTURES / "cip0017_gp_1_16_compat.pickle"))
    assert isinstance(m, GPy.models.GPRegression)
    assert m.optimizer_array.size == 3
    assert np.isfinite(float(np.asarray(m.log_likelihood()).item()))
    assert m.checkgrad()


def test_1_20_exact_gp_pickle_fixture_preserves_prior_and_ties():
    m = GPy.load(str(FIXTURES / "cip0017_gp_1_20.pickle"))
    assert isinstance(m, GPy.models.GPRegression)
    # 6 raw params minus 1 tied variance = 5 optimizer params
    assert m.size == 6
    assert m.optimizer_array.size == 5
    assert m._has_ties()
    assert m.log_prior() != 0.0
    assert m.checkgrad()


def test_1_20_sparse_gp_pickle_fixture_preserves_prior():
    sm = GPy.load(str(FIXTURES / "cip0017_sparse_gp_1_20.pickle"))
    assert isinstance(sm, GPy.models.SparseGPRegression)
    assert sm.optimizer_array.size == 13
    assert sm.log_prior() != 0.0
    assert sm.checkgrad()


def test_save_model_load_model_roundtrip_exact_with_ties_and_sparse(tmp_path):
    rng = np.random.default_rng(23)
    X = rng.normal(size=(12, 2))
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(12, 1))

    # Exact GP with a tie
    m = GPy.models.GPRegression(X, Y, kernel=GPy.kern.RBF(2) + GPy.kern.Matern32(2))
    m.tie_to("sum.Mat32.variance", "sum.rbf.variance")
    base = str(tmp_path / "exact_tied")
    m.save_model(base, compress=True, save_data=True)
    m2 = GPy.models.GPRegression.load_model(base + ".zip")
    assert m2._has_ties()
    assert m2.optimizer_array.size == m.optimizer_array.size
    np.testing.assert_allclose(m2.param_array, m.param_array)
    np.testing.assert_allclose(m2.log_likelihood(), m.log_likelihood())

    # Sparse GP uncompressed
    sm = GPy.models.SparseGPRegression(X, Y, num_inducing=4)
    sbase = str(tmp_path / "sparse_gp")
    sm.save_model(sbase, compress=False, save_data=True)
    sm2 = GPy.models.SparseGPRegression.load_model(sbase + ".json")
    np.testing.assert_allclose(sm2.param_array, sm.param_array)
    np.testing.assert_allclose(sm2.log_likelihood(), sm.log_likelihood())


def test_model_to_dict_schema_for_representative_models():
    rng = np.random.default_rng(29)
    X = rng.normal(size=(10, 2))
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(10, 1))
    Y_bin = (Y > 0).astype(float)

    exact = GPy.models.GPRegression(X, Y)
    d_exact = exact.to_dict()
    assert d_exact["class"] == "GPy.models.GPRegression"
    assert {"X", "Y", "kernel", "likelihood", "inference_method", "name"} <= set(d_exact)

    sparse = GPy.models.SparseGPRegression(X, Y, num_inducing=4)
    d_sparse = sparse.to_dict()
    assert d_sparse["class"] == "GPy.models.SparseGPRegression"
    assert {"X", "Y", "Z", "kernel", "likelihood", "inference_method", "name"} <= set(d_sparse)

    clf = GPy.models.GPClassification(X, Y_bin)
    d_clf = clf.to_dict()
    assert d_clf["class"] == "GPy.models.GPClassification"
    assert {"X", "Y", "kernel", "likelihood", "inference_method", "name"} <= set(d_clf)


def test_parameterized_save_hdf5_roundtrip_exact_and_sparse(monkeypatch, tmp_path):
    """Verify Parameterized.save(..., ftype='HDF5') writes datasets and param_array cleanly."""
    store = {}

    class _FakeFile:
        def __init__(self, filename, mode):
            self._data = store.setdefault(str(filename), {})

        def create_dataset(self, name, shape, dtype):
            arr = np.empty(shape, dtype=dtype)
            self._data[name] = arr
            return arr

        def close(self):
            pass

    fake_h5py = types.ModuleType("h5py")
    fake_h5py.File = _FakeFile
    monkeypatch.setitem(sys.modules, "h5py", fake_h5py)

    rng = np.random.default_rng(31)
    X = rng.normal(size=(10, 2))
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(10, 1))

    for tag, make in (
        ("exact", lambda: GPy.models.GPRegression(X, Y)),
        ("sparse", lambda: GPy.models.SparseGPRegression(X, Y, num_inducing=4)),
    ):
        m = make()
        m.randomize()
        path = tmp_path / f"{tag}.h5"
        m.save(str(path), ftype="HDF5")
        datasets = store[str(path)]
        assert "param_array" in datasets
        np.testing.assert_allclose(datasets["param_array"], m.param_array)

        m_reloaded = make()
        m_reloaded[:] = datasets["param_array"]
        np.testing.assert_allclose(m_reloaded.param_array, m.param_array)
        np.testing.assert_allclose(m_reloaded.log_likelihood(), m.log_likelihood())
