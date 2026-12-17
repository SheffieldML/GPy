# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
"""CIP-001E: safe serialized class resolution (no eval of file content)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import GPy
from GPy.core.model import Model
from GPy.util.serialization import resolve_gpy_class


def test_resolve_gpy_class_accepts_saved_model_class():
    cls = resolve_gpy_class("GPy.models.GPRegression", Model)
    assert cls is GPy.models.GPRegression


def test_resolve_gpy_class_rejects_expressions():
    malicious = (
        "__import__('os').system('true') and 0 or GPy.models.GPRegression"
    )
    with pytest.raises(ValueError, match="GPy"):
        resolve_gpy_class(malicious, Model)


def test_resolve_gpy_class_rejects_non_subclass():
    with pytest.raises(ValueError, match="subclass"):
        resolve_gpy_class("GPy.kern.RBF", Model)


def test_resolve_gpy_class_rejects_non_string():
    with pytest.raises(ValueError, match="string"):
        resolve_gpy_class(["GPy.models.GPRegression"], Model)


def test_load_model_roundtrip_still_works(tmp_path):
    X = np.linspace(0, 1, 8)[:, None]
    Y = np.sin(6 * X)
    m = GPy.models.GPRegression(X, Y)
    base = str(tmp_path / "ok_model")
    m.save_model(base, compress=False)
    loaded = Model.load_model(base + ".json")
    assert type(loaded) is GPy.models.GPRegression
    np.testing.assert_allclose(
        float(loaded.log_likelihood()), float(m.log_likelihood()), rtol=1e-10
    )


def test_load_model_rejects_eval_payload_without_side_effects(tmp_path):
    X = np.linspace(0, 1, 8)[:, None]
    Y = np.sin(6 * X)
    m = GPy.models.GPRegression(X, Y)
    base = str(tmp_path / "shared_model")
    m.save_model(base, compress=False)

    path = Path(base + ".json")
    marker = tmp_path / "gpy_poc.txt"
    data = json.loads(path.read_text())
    data["class"] = (
        f"__import__('builtins').open({str(marker)!r}, 'w').write('pwned') "
        f"and 0 or GPy.models.GPRegression"
    )
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError):
        Model.load_model(str(path))
    assert not marker.exists()


def test_load_model_rejects_nested_kernel_eval_payload(tmp_path):
    X = np.linspace(0, 1, 8)[:, None]
    Y = np.sin(6 * X)
    m = GPy.models.GPRegression(X, Y)
    base = str(tmp_path / "nested_model")
    m.save_model(base, compress=False)

    path = Path(base + ".json")
    marker = tmp_path / "nested_poc.txt"
    data = json.loads(path.read_text())
    data["kernel"]["class"] = (
        f"__import__('builtins').open({str(marker)!r}, 'w').write('pwned') "
        f"and 0 or GPy.kern.RBF"
    )
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError):
        Model.load_model(str(path))
    assert not marker.exists()
