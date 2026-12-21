"""User access to the vendored paramz modules warns (CIP-001F, CIP-0017 Phase 5a).

GPy 1.x registers its private paramz copy as ``sys.modules["paramz"]``. Code
outside GPy that reads from it gets a ``FutureWarning`` (``paramz-module``);
GPy's own code, ``GPy.load`` and ordinary model use stay silent.
"""

import importlib
import io
import pickle
import pkgutil
import sys
import warnings

import numpy as np
import pytest

import GPy
from GPy.util.deprecation import REGISTRY

VENDOR = "GPy.core.parameterization._paramz"

# A legacy pickle that names its class through the ``paramz`` alias.
LEGACY_PARAMZ_PICKLE = b"cparamz.transformations\nLogexp\n)\x81."


def _paramz_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    messages = [
        str(w.message)
        for w in caught
        if issubclass(w.category, FutureWarning) and str(w.message).startswith(REGISTRY["paramz-module"].feature)
    ]
    return result, messages, caught


def _import(name):
    return importlib.import_module(name)


@pytest.mark.parametrize(
    "access",
    [
        lambda: _import("paramz").Param,
        lambda: _import("paramz").Parameterized,
        lambda: _import("paramz").Model,
        lambda: _import("paramz").load,
        lambda: _import("paramz.transformations").Logexp,
        lambda: _import("paramz.caching").Cache_this,
        lambda: _import("paramz.core.observable_array").ObsAr,
        lambda: _import(VENDOR).Param,
        lambda: _import(VENDOR + ".transformations").Logexp,
    ],
    ids=[
        "paramz.Param",
        "paramz.Parameterized",
        "paramz.Model",
        "paramz.load",
        "paramz.transformations",
        "paramz.caching",
        "paramz.core.observable_array",
        "_paramz.Param",
        "_paramz.transformations",
    ],
)
def test_user_access_to_vendored_paramz_warns_once(access):
    _, messages, _ = _paramz_warnings(access)
    assert len(messages) == 1, messages


def test_warning_is_attributed_to_the_users_line():
    _, _, caught = _paramz_warnings(lambda: _import("paramz").Param)
    paramz_warnings = [w for w in caught if "vendored paramz" in str(w.message)]
    assert paramz_warnings and paramz_warnings[0].filename == __file__


def test_subclassing_paramz_model_warns():
    def define():
        paramz = _import("paramz")

        class M(paramz.Model):
            def objective_function(self):
                return 0.0

        return M

    _, messages, _ = _paramz_warnings(define)
    assert len(messages) >= 1


def test_registry_entry_is_not_carried_into_gpy2():
    entry = REGISTRY["paramz-module"]
    assert entry.since == "1.20"
    assert entry.gpy2_status == "not carried"
    assert "GPy.load" in entry.message()


def test_user_pickle_of_paramz_path_warns_and_loads():
    obj, messages, _ = _paramz_warnings(lambda: pickle.loads(LEGACY_PARAMZ_PICKLE))
    assert type(obj).__name__ == "Logexp"
    assert len(messages) >= 1


def test_gpy_load_of_the_same_pickle_is_silent():
    obj, messages, _ = _paramz_warnings(lambda: GPy.load(io.BytesIO(LEGACY_PARAMZ_PICKLE)))
    assert type(obj).__name__ == "Logexp"
    assert messages == []


def test_ordinary_model_use_is_silent():
    def use():
        rng = np.random.RandomState(0)
        X = rng.randn(12, 1)
        m = GPy.models.GPRegression(X, np.sin(X))
        m.kern.lengthscale.constrain_bounded(0.1, 10.0)
        m.kern.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0))
        m.optimize(max_iters=3)
        m.predict(X)
        m2 = pickle.loads(pickle.dumps(m))
        m2.tie_to("Gaussian_noise.variance", "rbf.variance")
        return GPy.models.GPRegression.from_dict(m.to_dict())

    _, messages, _ = _paramz_warnings(use)
    assert messages == []


def test_gpy_namespace_and_façade_imports_are_silent():
    def use():
        from GPy.core.parameterization import Param, Parameterized, ObsAr  # noqa: F401
        from GPy.core.parameterization.transformations import Logexp
        from GPy.core.parameterization.caching import Cache_this  # noqa: F401

        return Logexp()

    _, messages, _ = _paramz_warnings(use)
    assert messages == []


def test_every_vendored_module_warns_on_user_access():
    for info in pkgutil.walk_packages(_import(VENDOR).__path__, VENDOR + "."):
        importlib.import_module(info.name)
    names = [n for n in sys.modules if n == VENDOR or n.startswith(VENDOR + ".")]
    assert names
    for name in names:
        module = sys.modules[name]
        _, messages, _ = _paramz_warnings(lambda m=module: (m.__doc__, m.__name__))
        assert messages == [], f"dunder access must stay silent: {name}"
        public = [a for a in vars(module) if not a.startswith("__")]
        if not public:
            continue
        _, messages, _ = _paramz_warnings(lambda m=module, a=public[0]: getattr(m, a))
        assert len(messages) == 1, name


@pytest.mark.filterwarnings("ignore:The vendored paramz module:FutureWarning")
def test_module_identity_is_preserved():
    paramz = _import("paramz")
    assert sys.modules["paramz"] is _import(VENDOR)
    assert paramz.Param is GPy.core.parameterization.Param
    assert paramz.transformations.Logexp is GPy.core.parameterization.transformations.Logexp
