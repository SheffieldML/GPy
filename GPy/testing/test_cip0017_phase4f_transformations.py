"""CIP-0017 Phase 4f: GPy owns the transformations.

The implementation lives in ``GPy.core.parameterization.transformations``. The
historical ``paramz.transformations`` and ``_paramz.transformations`` paths
re-export the same class objects, and pickles written with either path load.
"""

import pathlib
import pickle

import numpy as np

import GPy
from GPy.core.parameterization import transformations as gpy_transformations
from GPy.core.parameterization._paramz import transformations as vendored_transformations
import paramz.transformations as paramz_transformations

PARAMETERIZATION = pathlib.Path(GPy.__file__).parent / "core" / "parameterization"

PUBLIC_NAMES = [
    "Exponent",
    "FIXED",
    "Logexp",
    "Logistic",
    "NegativeExponent",
    "NegativeLogexp",
    "Square",
    "Transformation",
    "UNFIXED",
    "__fixed__",
]

# A pickle written before Phase 4f: the class lives under the vendored module path.
LEGACY_LOGEXP_PICKLE = (
    b"\x80\x04\x95C\x00\x00\x00\x00\x00\x00\x00\x8c1GPy.core.parameterization._paramz."
    b"transformations\x94\x8c\x06Logexp\x94\x93\x94)\x81\x94."
)


def test_gpy_module_owns_the_implementation():
    source = (PARAMETERIZATION / "transformations.py").read_text(encoding="utf-8")
    import_lines = [line for line in source.splitlines() if line.startswith(("from ", "import "))]
    assert not [line for line in import_lines if "paramz" in line], import_lines
    assert "class Logexp(Transformation)" in source


def test_vendored_and_paramz_paths_export_the_same_objects():
    for name in PUBLIC_NAMES:
        gpy_obj = getattr(gpy_transformations, name)
        assert getattr(vendored_transformations, name) is gpy_obj, name
        assert getattr(paramz_transformations, name) is gpy_obj, name


def test_gpy_internal_modules_import_from_gpy_transformations():
    for relative in ("priorizable.py", "variational.py", "parameter_tree.py", "transformations.py"):
        source = (PARAMETERIZATION / relative).read_text(encoding="utf-8")
        assert "from paramz.transformations" not in source, relative


def test_legacy_pickle_loads_as_the_gpy_class():
    loaded = pickle.loads(LEGACY_LOGEXP_PICKLE)
    assert type(loaded) is gpy_transformations.Logexp


def test_new_pickles_load_through_the_gpy_path():
    loaded = pickle.loads(pickle.dumps(gpy_transformations.Logexp()))
    assert type(loaded) is gpy_transformations.Logexp


def test_logistic_round_trip_keeps_bounds_and_values():
    transform = gpy_transformations.Logistic(-2.0, 3.0)
    restored = pickle.loads(pickle.dumps(transform))
    x = np.linspace(-5, 5, 11)
    assert restored.lower == -2.0 and restored.upper == 3.0
    np.testing.assert_allclose(restored.f(x), transform.f(x))
