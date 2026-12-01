#!/usr/bin/env python3
"""Generate the CIP-0010 first-pass golden-value corpus.

Each canonical case writes two files under ``GPy/testing/fixtures/golden_corpus/``:

- ``<case>.npz``: fixed inputs (``X``, ``Y``, ``X_test``, plus ``Z`` for sparse
  models and ``X_init`` for GPLVM), fixed-parameter oracle outputs
  (``fixed_param_array``, ``fixed_log_likelihood``, ``fixed_gradient``,
  ``fixed_pred_mean``, ``fixed_pred_var``, and ``fixed_pred_q05`` /
  ``fixed_pred_q95`` where applicable), and post-optimisation oracle outputs
  (``opt_log_likelihood``, ``opt_param_array``, ``opt_pred_mean``,
  ``opt_pred_var``).
- ``<case>.json``: model metadata, recorded tolerances (strict for fixed-
  parameter value parity, looser for optimise parity), and the GPy/NumPy/SciPy
  /platform versions used to generate the artefact.

Run from the repository root::

    python scripts/generate_golden_corpus.py
"""

from __future__ import annotations

import json
import pathlib
import platform
import sys

import numpy as np
import scipy

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import GPy  # noqa: E402
from GPy.testing.test_cip0010_golden_corpus import (  # noqa: E402
    CORPUS_DIR,
    CORPUS_SPECS,
    build_case_model,
    generate_case_inputs,
)


def _env_metadata() -> dict[str, str]:
    return {
        "gpy": GPy.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def generate_all() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    env = _env_metadata()

    for spec in CORPUS_SPECS:
        name = spec["name"]
        inputs = generate_case_inputs(name)
        m = build_case_model(name, inputs)

        # Fixed-parameter oracle (value parity).
        fixed_param_array = np.asarray(m.param_array, dtype=np.float64).copy()
        fixed_ll = np.asarray(float(np.asarray(m.log_likelihood()).item()), dtype=np.float64)
        fixed_grad = np.asarray(m.gradient, dtype=np.float64).copy()
        pred_mean, pred_var = m.predict(inputs["X_test"])
        fixed_pred_mean = np.asarray(pred_mean, dtype=np.float64)
        fixed_pred_var = np.asarray(pred_var, dtype=np.float64)

        arrays: dict[str, np.ndarray] = {
            **inputs,
            "fixed_param_array": fixed_param_array,
            "fixed_log_likelihood": fixed_ll,
            "fixed_gradient": fixed_grad,
            "fixed_pred_mean": fixed_pred_mean,
            "fixed_pred_var": fixed_pred_var,
        }

        if spec["has_quantiles"]:
            q05, q95 = m.predict_quantiles(inputs["X_test"], quantiles=(5.0, 95.0))
            arrays["fixed_pred_q05"] = np.asarray(q05, dtype=np.float64)
            arrays["fixed_pred_q95"] = np.asarray(q95, dtype=np.float64)
        else:
            nl_mean, nl_var = m.predict_noiseless(inputs["X_test"])
            arrays["fixed_noiseless_mean"] = np.asarray(nl_mean, dtype=np.float64)
            arrays["fixed_noiseless_var"] = np.asarray(nl_var, dtype=np.float64)

        # Optimise parity oracle.
        m.optimize(optimizer="lbfgsb", max_iters=spec["max_iters"], messages=False)
        opt_ll = np.asarray(float(np.asarray(m.log_likelihood()).item()), dtype=np.float64)
        opt_param_array = np.asarray(m.param_array, dtype=np.float64).copy()
        opt_mean, opt_var = m.predict(inputs["X_test"])
        arrays["opt_log_likelihood"] = opt_ll
        arrays["opt_param_array"] = opt_param_array
        arrays["opt_pred_mean"] = np.asarray(opt_mean, dtype=np.float64)
        arrays["opt_pred_var"] = np.asarray(opt_var, dtype=np.float64)

        npz_path = CORPUS_DIR / f"{name}.npz"
        np.savez(npz_path, **arrays)

        meta = {
            "case": name,
            "description": spec["description"],
            "model_class": f"{type(m).__module__}.{type(m).__name__}",
            "serialized_class": m.to_dict()["class"],
            "schema_version": GPy.core.model.Model.SCHEMA_VERSION,
            "max_iters": spec["max_iters"],
            "has_quantiles": spec["has_quantiles"],
            "check_opt_predictions": spec["check_opt_predictions"],
            "generated_with": env,
            "tolerances": spec["tolerances"],
            "notes": spec["notes"],
        }
        json_path = CORPUS_DIR / f"{name}.json"
        json_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"wrote {npz_path.relative_to(REPO_ROOT)} and {json_path.relative_to(REPO_ROOT)} (ll={fixed_ll:.6f} -> {opt_ll:.6f})"
        )


if __name__ == "__main__":
    generate_all()
