#!/usr/bin/env python3
"""Inventory GPy's public API into a checked-in snapshot (CIP-0010 Workstream B).

The snapshot records the surface a GPy2 compatibility layer must support, and a
CI job diffs it so API changes are visible in review. Intentional changes
update ``API_INVENTORY.txt`` in the same pull request::

    python scripts/api_inventory.py --write     # regenerate the snapshot
    python scripts/api_inventory.py --check     # fail on an unrecorded diff
    python scripts/api_inventory.py             # print to stdout

Rule for "public" (CIP-0010, Workstream B). A name is public if any of these
holds:

1. It is listed in the ``__all__`` of a scanned namespace.
2. It is a user-facing class or function exported from one of ``NAMESPACES``
   (``GPy.models``, ``GPy.kern``, ``GPy.likelihoods``, ``GPy.mappings``, the
   inference entry points, the top-level ``GPy`` names). The CIP also asks for
   "appears in Sphinx or tutorial docs"; the script approximates this with
   "exported from the namespace", since documentation is not machine-checkable.
3. It is named in the behavioural checklist (``BEHAVIOUR``): ``optimize``,
   ``predict``, ``to_dict``, constraint and prior methods, and so on.

Out of scope: underscore-prefixed names, test-only symbols, and anything not
defined in GPy itself (re-exported NumPy or SciPy objects). Exceptions are
listed here, not hidden: classes whose constructor needs arguments the script
cannot guess are recorded with ``params: <not default-constructible>``.

For kernels and likelihoods the snapshot also lists the parameter names and
constraints of a default-constructed instance, for example ``rbf.variance``
with ``+ve``. The inventory is the checklist for the successor layer.
"""

from __future__ import annotations

import argparse
import difflib
import importlib
import inspect
import pathlib
import re
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "API_INVENTORY.txt"

# Inventory the checkout this script lives in, not an installed copy.
sys.path.insert(0, str(ROOT))

NAMESPACES = [
    "GPy",
    "GPy.models",
    "GPy.kern",
    "GPy.likelihoods",
    "GPy.mappings",
    "GPy.inference.latent_function_inference",
    "GPy.inference.mcmc",
    "GPy.inference.optimization",
    "GPy.core.parameterization.priors",
    "GPy.core.parameterization.transformations",
]

# Namespaces whose exported classes get a parameter-and-constraint listing.
PARAMETER_NAMESPACES = {"GPy.kern": ("input_dim",), "GPy.likelihoods": (), "GPy.mappings": None}

# Behavioural checklist (CIP-0010): class -> methods users depend on.
BEHAVIOUR = {
    "GPy.core.Model": [
        "optimize",
        "optimize_restarts",
        "log_likelihood",
        "objective_function",
        "checkgrad",
        "randomize",
        "set_prior",
    ],
    "GPy.core.GP": [
        "predict",
        "predict_noiseless",
        "predict_quantiles",
        "predict_jacobian",
        "posterior_samples_f",
        "posterior_samples",
        "log_predictive_density",
        "to_dict",
        "from_dict",
        "save_model",
        "load_model",
        "set_XY",
        "set_X",
        "set_Y",
    ],
    "GPy.core.Parameterized": [
        "constrain",
        "constrain_positive",
        "constrain_negative",
        "constrain_bounded",
        "constrain_fixed",
        "fix",
        "unfix",
        "unconstrain",
        "set_prior",
        "unset_priors",
        "parameter_names",
        "__getitem__",
        "__setitem__",
        "save",
        "pickle",
    ],
}

_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _signature(obj) -> str:
    """Signature text; for classes the ``__init__`` signature without ``self``.

    GPy's metaclasses make ``inspect.signature(cls)`` report ``(*args, **kw)``.
    """
    try:
        if inspect.isclass(obj):
            params = list(inspect.signature(obj.__init__).parameters.values())[1:]
            sig = inspect.Signature(params)
        else:
            sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "(<signature unavailable>)"
    return _ADDRESS.sub("", str(sig))


def _defined_in_gpy(obj) -> bool:
    return str(getattr(obj, "__module__", "")).startswith("GPy")


def _public_names(module) -> list[str]:
    declared = getattr(module, "__all__", None)
    if declared is not None:
        return sorted(n for n in declared if not n.startswith("_"))
    names = []
    for name, obj in vars(module).items():
        if name.startswith("_"):
            continue
        if (inspect.isclass(obj) or inspect.isfunction(obj)) and _defined_in_gpy(obj):
            names.append(name)
    return sorted(names)


def _constraint_names(param) -> str:
    try:
        names = sorted(str(c) for c in param.constraints.properties())
    except Exception:
        return "?"
    return ",".join(names) if names else "none"


def _parameters(cls, ctor_args) -> list[str]:
    if ctor_args is None:
        return ["  params: <not listed>"]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj = cls(*([1] * len(ctor_args)))
        return [f"  param {p.name}: {_constraint_names(p)}" for p in obj.flattened_parameters]
    except Exception:
        return ["  params: <not default-constructible>"]


def _namespace_lines(namespace: str) -> list[str]:
    module = importlib.import_module(namespace)
    lines = [f"[{namespace}]"]
    ctor_args = PARAMETER_NAMESPACES.get(namespace)
    for name in _public_names(module):
        obj = getattr(module, name, None)
        if obj is None:
            lines.append(f"{name}: <missing>")
            continue
        qualified = f"{namespace}.{name}"
        if inspect.isclass(obj):
            lines.append(f"class {qualified}{_signature(obj)}")
            if namespace in PARAMETER_NAMESPACES:
                lines.extend(_parameters(obj, ctor_args))
        elif inspect.isfunction(obj):
            lines.append(f"def {qualified}{_signature(obj)}")
        else:
            lines.append(f"{qualified}: {type(obj).__name__}")
    return lines


def _behaviour_lines() -> list[str]:
    lines = ["[behaviour checklist]"]
    for dotted, methods in BEHAVIOUR.items():
        module_name, _, cls_name = dotted.rpartition(".")
        cls = getattr(importlib.import_module(module_name), cls_name)
        for method in methods:
            member = inspect.getattr_static(cls, method, None)
            if member is None:
                lines.append(f"{dotted}.{method}: <missing>")
                continue
            owner = next((k.__name__ for k in cls.__mro__ if method in vars(k)), "?")
            func = getattr(cls, method)
            lines.append(f"{dotted}.{method}{_signature(func)}  # defined on {owner}")
    return lines


HEADER = """\
# GPy public API inventory (CIP-0010 Workstream B). Generated; do not edit.
# Regenerate with: python scripts/api_inventory.py --write
# The rule for "public" is the docstring of scripts/api_inventory.py.
# Changes here are API changes: update this file in the same PR as the code."""


def build() -> str:
    sections = [HEADER]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for namespace in NAMESPACES:
            sections.append("\n".join(_namespace_lines(namespace)))
        sections.append("\n".join(_behaviour_lines()))
    return "\n\n".join(sections) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="regenerate API_INVENTORY.txt")
    group.add_argument("--check", action="store_true", help="fail if the snapshot is out of date")
    args = parser.parse_args(argv)

    text = build()
    if args.write:
        SNAPSHOT.write_text(text)
        print(f"wrote {SNAPSHOT.name} ({text.count(chr(10))} lines)")
        return 0
    if args.check:
        recorded = SNAPSHOT.read_text() if SNAPSHOT.exists() else ""
        if recorded == text:
            print("API inventory matches the snapshot.")
            return 0
        diff = difflib.unified_diff(
            recorded.splitlines(), text.splitlines(), "API_INVENTORY.txt (recorded)", "current", lineterm=""
        )
        print("\n".join(diff))
        print(
            "\nThe public API changed. If the change is intended, run "
            "`python scripts/api_inventory.py --write` and commit API_INVENTORY.txt.",
            file=sys.stderr,
        )
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
