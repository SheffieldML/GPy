#!/usr/bin/env python3
"""Audit GPy's pure numerical ("ops") modules against the CIP-0016 rules.

An ops module is any ``GPy/**/*_ops.py`` file (outside ``GPy/testing``) plus
the modules in ``EXTRA_OPS_MODULES``. The audit reports departures from the
ops-module rules in ``cip/cip0016.md`` so that new ones are visible in review.

Rules checked (rule ids match the CIP):

``R1``  functional, no mutation: subscript assignment, ``out=``,
        ``fill_diagonal`` / ``fill`` / ``put`` style calls, augmented
        assignment to a function parameter.
``R2``  no framework objects: imports of ``Param`` machinery, caching,
        ``ObsAr`` or paramz.
``R3``  static control flow: ``while`` loops and ``if`` tests that call into
        NumPy/SciPy (a heuristic for branching on array values).
``R4``  explicit precision: float32 / downcasting.
``R5``  explicit randomness: global ``np.random`` or ``random`` use.
``R6``  linear algebra through one thin layer: direct SciPy or
        ``GPy.util.linalg`` / ``GPy.util.diag`` imports (informational).
``R7``  structured state: returning a ``dict`` literal or ``dict(...)``.

Usage::

    python scripts/ops_audit.py                  # print the report
    python scripts/ops_audit.py --write-baseline # refresh the checked-in baseline
    python scripts/ops_audit.py --check          # fail on findings not in the baseline
    python scripts/ops_audit.py --list           # print the ops-module paths (for Ruff)

``--check`` fails only on findings that are not in the baseline, so existing
departures are tracked and cannot grow. Fixing one and refreshing the baseline
is a deliberate, reviewable step. Framework imports (R2) are never baselined:
they always fail ``--check``.

The audit never imports GPy or JAX; it only parses source.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "scripts" / "ops_audit_baseline.json"

# Modules that are ops modules by role but do not follow the ``*_ops.py`` name.
EXTRA_OPS_MODULES = ["GPy/util/sparse_linalg.py"]

FRAMEWORK_MODULES = (
    "paramz",
    "GPy.core.parameterization",
    "GPy.core.parameterization.caching",
)
FRAMEWORK_NAMES = {"Param", "Parameterized", "Cache_this", "ObsAr", "ParamConcatenation"}
LINALG_WRAPPER_MODULES = ("GPy.util.linalg", "GPy.util.diag")
INPLACE_CALLS = {"fill_diagonal", "fill", "put", "putmask", "place", "copyto", "resize"}
NUMERIC_ROOTS = {"np", "numpy", "scipy", "sp", "jnp"}


def find_ops_modules() -> list[Path]:
    found = {p for p in (ROOT / "GPy").rglob("*_ops.py") if "testing" not in p.relative_to(ROOT).parts}
    found.update(ROOT / rel for rel in EXTRA_OPS_MODULES if (ROOT / rel).exists())
    return sorted(found)


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _resolve_import(module_path: Path, node: ast.ImportFrom) -> str:
    """Resolve a (possibly relative) ``from`` import to a dotted GPy path."""
    mod = node.module or ""
    if node.level == 0:
        return mod
    pkg = list(module_path.relative_to(ROOT).with_suffix("").parts[:-1])
    base = pkg[: len(pkg) - (node.level - 1)] if node.level > 1 else pkg
    return ".".join(base + ([mod] if mod else []))


class Auditor(ast.NodeVisitor):
    def __init__(self, path: Path, source: str) -> None:
        self.path = path
        self.lines = source.splitlines()
        self.findings: list[dict] = []
        self.func_stack: list[tuple[str, set[str]]] = []

    # -- helpers ---------------------------------------------------------
    def _add(self, rule: str, kind: str, node: ast.AST) -> None:
        line = self.lines[node.lineno - 1].strip() if node.lineno <= len(self.lines) else ""
        func = self.func_stack[-1][0] if self.func_stack else "<module>"
        self.findings.append(
            {
                "file": self.path.relative_to(ROOT).as_posix(),
                "rule": rule,
                "kind": kind,
                "function": func,
                "line": node.lineno,
                "source": line,
            }
        )

    def _params(self) -> set[str]:
        return self.func_stack[-1][1] if self.func_stack else set()

    # -- structure -------------------------------------------------------
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        args = node.args
        names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
        self.func_stack.append((node.name, names))
        self.generic_visit(node)
        self.func_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    # -- imports (R2, R6, R5, R4) ---------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_import(alias.name, [], node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        full = _resolve_import(self.path, node)
        self._check_import(full, [a.name for a in node.names], node)

    def _check_import(self, module: str, names: list[str], node: ast.AST) -> None:
        in_framework_module = any(module == m or module.startswith(m + ".") for m in FRAMEWORK_MODULES)
        if in_framework_module or any(n in FRAMEWORK_NAMES for n in names):
            self._add("R2", "framework-import", node)
        if module in ("scipy", "scipy.linalg") or module.startswith("scipy."):
            self._add("R6", "scipy-import", node)
        for m in LINALG_WRAPPER_MODULES:
            parent = m.rsplit(".", 1)[0]
            if (
                module == m
                or module.startswith(m + ".")
                or (module == parent and any(n in ("linalg", "diag") for n in names))
            ):
                self._add("R6", "gpy-linalg-wrapper-import", node)
                break
        if module == "random" or module.startswith("numpy.random"):
            self._add("R5", "random-import", node)
        if "cython" in module.lower():
            self._add("R6", "cython-import", node)

    # -- mutation (R1) ---------------------------------------------------
    def _check_target(self, target: ast.AST, node: ast.AST) -> None:
        if isinstance(target, ast.Subscript):
            self._add("R1", "subscript-assignment", node)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._check_target(elt, node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for t in node.targets:
            self._check_target(t, node)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Subscript):
            self._add("R1", "subscript-assignment", node)
        elif isinstance(node.target, ast.Name) and node.target.id in self._params():
            self._add("R1", "augassign-to-parameter", node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _dotted(node.func)
        leaf = name.rsplit(".", 1)[-1]
        if any(kw.arg == "out" for kw in node.keywords):
            self._add("R1", "out-argument", node)
        if leaf in INPLACE_CALLS:
            self._add("R1", f"inplace-call:{leaf}", node)
        if name.startswith(("np.random", "numpy.random")):
            self._add("R5", "global-random", node)
        if leaf == "astype" and any("float32" in ast.unparse(a) for a in node.args):
            self._add("R4", "downcast", node)
        if leaf in ("diag.add", "add") and name.startswith("diag."):
            self._add("R1", "inplace-call:diag.add", node)
        self.generic_visit(node)

    # -- control flow (R3) and precision (R4) ---------------------------
    def visit_While(self, node: ast.While) -> None:
        self._add("R3", "while-loop", node)
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        for sub in ast.walk(node.test):
            if isinstance(sub, ast.Call):
                root = _dotted(sub.func).split(".", 1)[0]
                leaf = _dotted(sub.func).rsplit(".", 1)[-1]
                if root in NUMERIC_ROOTS or leaf in ("any", "all"):
                    self._add("R3", "branch-on-array-value", node)
                    break
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "float32":
            self._add("R4", "float32-reference", node)
        self.generic_visit(node)

    # -- structured state (R7) ------------------------------------------
    def visit_Return(self, node: ast.Return) -> None:
        values = [node.value] if node.value is not None else []
        if isinstance(node.value, ast.Tuple):
            values = list(node.value.elts)
        for v in values:
            is_dict = isinstance(v, ast.Dict) or (isinstance(v, ast.Call) and _dotted(v.func) == "dict")
            if is_dict:
                self._add("R7", "dict-return", node)
        self.generic_visit(node)


def audit() -> list[dict]:
    findings: list[dict] = []
    for path in find_ops_modules():
        source = path.read_text()
        auditor = Auditor(path, source)
        auditor.visit(ast.parse(source, filename=str(path)))
        findings.extend(auditor.findings)
    return sorted(findings, key=lambda f: (f["file"], f["line"], f["rule"], f["kind"]))


def _key(f: dict) -> tuple[str, str, str, str, str]:
    """Baseline identity: stable under line-number drift."""
    return (f["file"], f["rule"], f["kind"], f["function"], f["source"])


def to_baseline(findings: list[dict]) -> dict:
    counts = Counter(_key(f) for f in findings)
    entries = [
        {"file": k[0], "rule": k[1], "kind": k[2], "function": k[3], "source": k[4], "count": n}
        for k, n in sorted(counts.items())
    ]
    return {
        "description": "CIP-0016 ops-module audit baseline; regenerate with scripts/ops_audit.py --write-baseline",
        "modules": [p.relative_to(ROOT).as_posix() for p in find_ops_modules()],
        "findings": entries,
    }


def print_report(findings: list[dict]) -> None:
    modules = find_ops_modules()
    print(f"Audited {len(modules)} ops modules:")
    for p in modules:
        print(f"  {p.relative_to(ROOT).as_posix()}")
    by_rule = Counter(f["rule"] for f in findings)
    print(f"\n{len(findings)} findings: " + ", ".join(f"{r}={by_rule[r]}" for r in sorted(by_rule)))
    for f in findings:
        print(f"{f['file']}:{f['line']}: {f['rule']} {f['kind']} [{f['function']}] {f['source']}")


def check(findings: list[dict]) -> int:
    if not BASELINE.exists():
        print(f"Baseline missing: {BASELINE.relative_to(ROOT)}", file=sys.stderr)
        return 2
    baseline = json.loads(BASELINE.read_text())
    allowed = Counter()
    for e in baseline["findings"]:
        allowed[(e["file"], e["rule"], e["kind"], e["function"], e["source"])] = e["count"]
    framework = [f for f in findings if f["rule"] == "R2"]
    if framework:
        print("Framework imports are not allowed in ops modules (CIP-0016 R2):", file=sys.stderr)
        for f in framework:
            print(f"  {f['file']}:{f['line']}: {f['source']}", file=sys.stderr)
        return 1
    current = Counter(_key(f) for f in findings)
    new = []
    for k, n in current.items():
        extra = n - allowed.get(k, 0)
        if extra > 0:
            new.append((k, extra))
    gone = [k for k, n in allowed.items() if current.get(k, 0) < n]
    if new:
        print("New ops-module departures not in the baseline:", file=sys.stderr)
        for k, extra in sorted(new):
            print(f"  {k[0]}: {k[1]} {k[2]} [{k[3]}] {k[4]} (x{extra})", file=sys.stderr)
        print(
            "\nFix them, or if intentional run `python scripts/ops_audit.py --write-baseline` "
            "and justify the change in the PR (CIP-0016).",
            file=sys.stderr,
        )
        return 1
    if gone:
        print(f"{len(gone)} baseline entries no longer occur; refresh with --write-baseline to record the improvement.")
    print(f"ops audit OK: {len(findings)} findings, none new.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true", help="print ops-module paths")
    args = ap.parse_args(argv)
    if args.list:
        print("\n".join(p.relative_to(ROOT).as_posix() for p in find_ops_modules()))
        return 0
    findings = audit()
    if args.write_baseline:
        BASELINE.write_text(json.dumps(to_baseline(findings), indent=2) + "\n")
        print(f"Wrote {BASELINE.relative_to(ROOT)} ({len(findings)} findings)")
        return 0
    if args.check:
        return check(findings)
    print_report(findings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
