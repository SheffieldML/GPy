"""CIP-0017 Phase 4f: Parameterized, Param, ObsAr, Priorizable and Model are off paramz.

None of the public model-layer classes inherit from any vendored ``_paramz``
class, and none of the core parameterization modules import ``paramz``.
Historical ``paramz.*`` paths re-export the GPy classes so legacy pickles load.
"""

import pathlib
import pickle

import numpy as np

import GPy
from GPy.core.parameterization import ObsAr, Param, Parameterized
from GPy.core.parameterization.priorizable import Priorizable
import paramz

GPY_ROOT = pathlib.Path(GPy.__file__).parent
PARAMETERIZATION = GPY_ROOT / "core" / "parameterization"


def test_model_layer_mros_have_no_paramz_classes():
    for cls in (Parameterized, Param, ObsAr, Priorizable, GPy.core.Model, GPy.models.GPRegression):
        for base in cls.__mro__:
            assert "_paramz" not in base.__module__, (cls, base)


def test_core_modules_have_no_paramz_imports():
    files = [
        PARAMETERIZATION / "parameterized.py",
        PARAMETERIZATION / "param.py",
        PARAMETERIZATION / "priorizable.py",
        PARAMETERIZATION / "variational.py",
        PARAMETERIZATION / "observable_array.py",
        PARAMETERIZATION / "parameter_tree.py",
        PARAMETERIZATION / "transformations.py",
        GPY_ROOT / "core" / "model.py",
    ]
    for path in files:
        source = path.read_text(encoding="utf-8")
        import_lines = [line for line in source.splitlines() if line.startswith(("from ", "import "))]
        bad = [line for line in import_lines if "paramz" in line]
        assert not bad, (path.name, bad)


def test_paramz_aliases_point_to_gpy_classes():
    assert Parameterized is paramz.Parameterized
    assert Param is paramz.Param
    assert ObsAr is paramz.ObsAr


def test_legacy_param_pickle_loads_as_gpy_param():
    p = Param("lengthscale", np.array([1.5, 2.5]))
    ascii_blob = pickle.dumps(p, protocol=0)
    for legacy_path in (
        b"paramz.param",
        b"GPy.core.parameterization._paramz.param",
    ):
        patched = ascii_blob.replace(b"GPy.core.parameterization.param", legacy_path)
        loaded = pickle.loads(patched)
        assert type(loaded) is Param
        np.testing.assert_array_equal(loaded.values, p.values)


def test_gp_parity_check_passes(monkeypatch):
    monkeypatch.setenv("GPY_CHECK_PARAMETER_TREE", "1")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(15, 1))
    Y = np.sin(X) + 0.1 * rng.normal(size=(15, 1))
    m = GPy.models.GPRegression(X, Y)
    m.optimize(max_iters=5)
    assert np.isfinite(m.log_likelihood())
