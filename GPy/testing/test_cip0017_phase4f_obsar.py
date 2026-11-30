"""CIP-0017 Phase 4f-2: GPy owns ObsAr, Observable, Pickleable, and lists_and_dicts.

``ObsAr`` no longer inherits from any vendored paramz class. Historical
``paramz.core.*`` and ``_paramz.core.*`` paths re-export the same class objects
so legacy pickles continue to load.
"""

import pathlib
import pickle

import numpy as np

import GPy
from GPy.core.parameterization import (
    ObsAr,
    Pickleable,
    lists_and_dicts,
    observable,
)
from GPy.core.parameterization._paramz.core import (
    lists_and_dicts as vendored_lists_and_dicts,
    observable as vendored_observable,
    observable_array as vendored_observable_array,
    pickleable as vendored_pickleable,
)
import paramz.core.lists_and_dicts as paramz_lists_and_dicts
import paramz.core.observable as paramz_observable
import paramz.core.observable_array as paramz_observable_array
import paramz.core.pickleable as paramz_pickleable

PARAMETERIZATION = pathlib.Path(GPy.__file__).parent / "core" / "parameterization"


def test_obsar_mro_has_no_paramz_classes():
    for cls in ObsAr.__mro__:
        assert "_paramz" not in cls.__module__, cls


def test_gpy_modules_have_no_paramz_imports():
    for filename in ("lists_and_dicts.py", "observable.py", "pickleable.py", "observable_array.py"):
        source = (PARAMETERIZATION / filename).read_text(encoding="utf-8")
        import_lines = [line for line in source.splitlines() if line.startswith(("from ", "import "))]
        assert not [line for line in import_lines if "paramz" in line], (filename, import_lines)


def test_vendored_and_paramz_paths_export_the_same_objects():
    assert ObsAr is vendored_observable_array.ObsAr is paramz_observable_array.ObsAr
    assert Pickleable is vendored_pickleable.Pickleable is paramz_pickleable.Pickleable
    assert observable.Observable is vendored_observable.Observable is paramz_observable.Observable
    for name in ("IntArrayDict", "ArrayList", "ObserverList", "intarray_default_factory"):
        gpy_obj = getattr(lists_and_dicts, name)
        assert getattr(vendored_lists_and_dicts, name) is gpy_obj, name
        assert getattr(paramz_lists_and_dicts, name) is gpy_obj, name


def test_legacy_obsar_pickles_load_as_gpy_obsar():
    arr = ObsAr(np.arange(6.0).reshape(2, 3))
    ascii_blob = pickle.dumps(arr, protocol=0)
    for legacy_path in (
        b"paramz.core.observable_array",
        b"GPy.core.parameterization._paramz.core.observable_array",
    ):
        patched = ascii_blob.replace(b"GPy.core.parameterization.observable_array", legacy_path)
        loaded = pickle.loads(patched)
        assert type(loaded) is ObsAr
        np.testing.assert_array_equal(loaded.values, arr.values)


def test_obsar_notifies_observers_and_copy_clears_them():
    arr = ObsAr(np.array([1.0, 2.0]))
    seen = []

    class Watcher:
        def on_change(self, subject, which=None):
            seen.append((subject, which))

    w = Watcher()
    arr.add_observer(w, w.on_change)
    arr[0] = 5.0
    assert len(seen) == 1
    copied = arr.copy()
    assert type(copied) is ObsAr
    copied[0] = 9.0
    assert len(seen) == 1
