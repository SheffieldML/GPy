#!/usr/bin/env python3
"""Fit a fixed model set and save pickle / save_model / to_dict fixtures.

Run under the *baseline* GPy release whose version you want recorded::

    uv venv -p 3.12 /tmp/v115 && VIRTUAL_ENV=/tmp/v115 uv pip install "GPy==1.15.0"
    /tmp/v115/bin/python release_validation/persistence/make_fixtures.py \\
      --out release_validation/persistence/fixtures/1.15.0
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

import GPy


def _data(n=40, d=1, seed=1):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-3, 3, (n, d))
    Y = np.sin(X).sum(1, keepdims=True) + 0.1 * rng.randn(n, 1)
    return X, Y


def _models():
    X, Y = _data()
    Xc, _ = _data(30)
    Yc = (Xc > 0).astype(float)
    X2, Y2 = _data(20, seed=2)
    yield "GPRegression", GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))
    yield "SparseGPRegression", GPy.models.SparseGPRegression(X, Y, num_inducing=8)
    yield "GPClassification", GPy.models.GPClassification(Xc, Yc)
    yield "SparseGPClassification", GPy.models.SparseGPClassification(Xc, Yc, num_inducing=8)
    k = GPy.util.multioutput.ICM(1, 2, GPy.kern.RBF(1))
    yield (
        "GPCoregionalizedRegression",
        GPy.models.GPCoregionalizedRegression([X[:20], X2], [Y[:20], Y2 + 1], kernel=k),
    )
    yield "GPHeteroscedasticRegression", GPy.models.GPHeteroscedasticRegression(X, Y, GPy.kern.RBF(1))
    yield "WarpedGP", GPy.models.WarpedGP(X, np.exp(Y))
    Ym = np.random.RandomState(0).randn(30, 4)
    yield "BayesianGPLVM", GPy.models.BayesianGPLVM(Ym, 2, num_inducing=6)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Output directory for this baseline version")
    p.add_argument("--max-iters", type=int, default=50)
    args = p.parse_args(argv)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = {"gpy_version": GPy.__version__, "models": []}
    Xtest = np.array([[0.0], [0.5], [1.0]])

    for name, model in _models():
        try:
            model.optimize(max_iters=args.max_iters)
        except Exception as exc:  # noqa: BLE001 — record and continue
            meta["models"].append({"name": name, "error": f"{type(exc).__name__}: {exc}"})
            continue

        stem = out / name
        stem.mkdir(exist_ok=True)
        with open(stem / "model.pkl", "wb") as f:
            pickle.dump(model, f)
        try:
            model.save_model(str(stem / "model.json"), compress=False, save_data=True)
        except Exception as exc:  # noqa: BLE001
            (stem / "save_model_error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        try:
            (stem / "to_dict.json").write_text(json.dumps(model.to_dict(), default=str))
        except Exception as exc:  # noqa: BLE001
            (stem / "to_dict_error.txt").write_text(f"{type(exc).__name__}: {exc}\n")

        pred = {}
        try:
            if name == "GPCoregionalizedRegression":
                Xt = np.hstack([Xtest, np.ones((3, 1))])
                mu, var = model.predict(Xt, Y_metadata={"output_index": np.ones((3, 1), dtype=int)})
            elif name == "GPHeteroscedasticRegression":
                # Noise length follows training N; predict needs output_index for new X.
                mu, var = model.predict(
                    Xtest, Y_metadata={"output_index": np.zeros((3, 1), dtype=int)}
                )
            elif name == "BayesianGPLVM":
                mu, var = model.predict(model.X.mean.values[:3])
            else:
                mu, var = model.predict(Xtest)
            pred = {
                "mu": np.asarray(mu, dtype=float).ravel()[:6].tolist(),
                "var": np.asarray(var, dtype=float).ravel()[:6].tolist(),
            }
        except Exception as exc:  # noqa: BLE001
            pred = {"error": f"{type(exc).__name__}: {exc}"}
        (stem / "predictions.json").write_text(json.dumps(pred, indent=2) + "\n")
        meta["models"].append({"name": name, "ok": True})

    (out / "META.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote fixtures to {out} under GPy {GPy.__version__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
