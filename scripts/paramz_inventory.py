#!/usr/bin/env python3
"""Inventory uses of the paramz-backed parameter layer (CIP-0017 Phase 0).

CIP-0017 replaces ``Param``, ``Parameterized``, the observer machinery and the
index operations with a parameter tree. Before any code moves, this script
records every use of those names outside the vendored copy, so the work is
sized from evidence rather than from memory. The snapshot is checked in and a
test fails when it is stale::

    python scripts/paramz_inventory.py --write     # regenerate the snapshot
    python scripts/paramz_inventory.py --check     # fail on an unrecorded diff
    python scripts/paramz_inventory.py             # print totals and line numbers

Scope. Python files under ``GPy/`` and ``scripts/``, excluding the vendored
``_paramz`` package itself. Each use is an attribute access, a name, an import
or a definition of one of the symbols in ``GROUPS``, found with the ``ast``
module, so strings and comments do not count.

The snapshot has the number of uses of each symbol in each file. It leaves out line
numbers and totals, which change when unrelated code moves and are wrong after a
merge of two branches that both changed them.

Each use gets a category (first matching rule wins):

1. ``test``: under ``GPy/testing/`` or a ``test_*.py`` file.
2. ``layer``: under ``GPy/core/parameterization/``, the code CIP-0017 replaces.
3. ``export``: an ``__init__.py`` re-exporting the symbol, which is how a name
   reaches users.
4. ``internal``: any other use in GPy or the scripts, which is GPy's own code
   relying on the symbol.

Separately, a symbol is ``api`` (public) if ``API_INVENTORY.txt`` names it, or
if ``REACHABILITY_OVERRIDES`` gives a reason. The inventory excludes underscore
names by its own rule, so an underscore symbol is only public through an
override. The snapshot lists the public subset with the inventory entry that
justifies each one, so reviewers can check the classification against the API.
"""

from __future__ import annotations

import argparse
import ast
import collections
import difflib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "PARAMZ_INVENTORY.txt"
API_SNAPSHOT = ROOT / "API_INVENTORY.txt"

SCAN_DIRS = ("GPy", "scripts")
VENDOR_PACKAGE = "_paramz"

GROUPS = {
    "class": (
        "Param",
        "Parameterized",
        "ObsAr",
        "Pickleable",
        "ParamzModel",
        "paramz_load",
        "ParametersChangedMeta",
        "Cache_this",
        "Cacher",
    ),
    "notification": (
        "add_observer",
        "remove_observer",
        "notify_observers",
        "_notify_observers",
        "_trigger_params_changed",
        "parameters_changed",
    ),
    "index": (
        "_raveled_index",
        "_highest_parent_",
        "_parent_index_",
        "_add_to_index_operations",
        "_remove_from_index_operations",
    ),
    "vendor": ("paramz",),
}

SYMBOL_GROUP = {name: group for group, names in GROUPS.items() for name in names}

# Reachability the name-based rule cannot see. Each entry must cite where the
# public path goes through the symbol.
REACHABILITY_OVERRIDES = {
    "paramz_load": "called by GPy.load ([GPy] in API_INVENTORY.txt)",
    "paramz": "the vendored package name; reached through the public classes",
}

CATEGORY_ORDER = ("export", "layer", "internal", "test")


def _source_files(root: pathlib.Path):
    for directory in SCAN_DIRS:
        for path in sorted((root / directory).rglob("*.py")):
            relative = path.relative_to(root)
            if VENDOR_PACKAGE in relative.parts:
                continue
            yield relative.as_posix(), path


def find_uses(source: str):
    """Return ``(line, symbol, kind)`` for every use of a tracked symbol."""
    tree = ast.parse(source)
    uses = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in SYMBOL_GROUP:
            uses.add((node.lineno, node.attr, "attribute"))
        elif isinstance(node, ast.Name) and node.id in SYMBOL_GROUP:
            uses.add((node.lineno, node.id, "name"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in SYMBOL_GROUP:
                uses.add((node.lineno, node.name, "definition"))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.split(".")[0] == "paramz":
                uses.add((node.lineno, "paramz", "import"))
            for alias in node.names:
                if alias.name in SYMBOL_GROUP:
                    uses.add((node.lineno, alias.name, "import"))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "paramz":
                    uses.add((node.lineno, "paramz", "import"))
    return sorted(uses)


def _category(relative: str) -> str:
    parts = relative.split("/")
    if relative.startswith("GPy/testing/") or parts[-1].startswith("test_"):
        return "test"
    if relative.startswith("GPy/core/parameterization/"):
        return "layer"
    if parts[-1] == "__init__.py":
        return "export"
    return "internal"


def public_symbols(api_text: str):
    """Map each tracked symbol that the API inventory names to its evidence line."""
    evidence = {}
    lines = api_text.splitlines()
    for symbol in SYMBOL_GROUP:
        pattern = re.compile(rf"\b{re.escape(symbol)}\b")
        for number, line in enumerate(lines, start=1):
            if pattern.search(line):
                evidence[symbol] = (number, line.strip())
                break
        if symbol in REACHABILITY_OVERRIDES and symbol not in evidence:
            evidence[symbol] = (0, REACHABILITY_OVERRIDES[symbol])
    return evidence


def collect(root: pathlib.Path = ROOT):
    api_text = (root / "API_INVENTORY.txt").read_text(encoding="utf-8")
    evidence = public_symbols(api_text)
    rows = []
    for relative, path in _source_files(root):
        for line, symbol, kind in find_uses(path.read_text(encoding="utf-8")):
            rows.append((_category(relative), relative, line, symbol, kind, SYMBOL_GROUP[symbol]))
    return rows, evidence


def _public_subset(evidence, cite_lines: bool):
    out = ["[public subset] (symbols named in API_INVENTORY.txt, or overridden with a reason)"]
    for symbol in sorted(evidence):
        number, text = evidence[symbol]
        where = "override" if not number else f"API_INVENTORY.txt:{number}" if cite_lines else "API_INVENTORY.txt"
        out.append(f"{symbol}  <- {where}  {text}")
    return out


def build(root: pathlib.Path = ROOT) -> str:
    """The snapshot: the number of uses of each symbol in each file.

    It has no line numbers and no totals. Moving code then leaves it unchanged, and
    merging two branches that each have a current snapshot gives a current one.
    """
    rows, evidence = collect(root)
    out = [
        "# GPy paramz-backed parameter layer inventory (CIP-0017 Phase 0). Generated; do not edit.",
        "# Regenerate with: python scripts/paramz_inventory.py --write",
        "# The rules for each category are in the docstring of scripts/paramz_inventory.py.",
        "# Recorded uses outside the vendored _paramz package, counted from the AST.",
        "# For line numbers and totals, run the script without an option.",
        "",
        *_public_subset(evidence, cite_lines=False),
    ]
    counts = collections.Counter((cat, relative, symbol, kind, group) for cat, relative, _, symbol, kind, group in rows)
    for category in CATEGORY_ORDER:
        out += ["", f"[{category}]"]
        for key in sorted(k for k in counts if k[0] == category):
            _cat, relative, symbol, kind, group = key
            out.append(f"{relative}  {symbol}  ({group}, {kind})  {counts[key]}")
    return "\n".join(out) + "\n"


def report(root: pathlib.Path = ROOT) -> str:
    """Totals by symbol, and the line number of every use. Printed, not checked in."""
    rows, evidence = collect(root)
    out = ["[counts by symbol] (api: yes if the symbol is public; see [public subset])"]
    totals = collections.Counter()
    by_symbol = collections.defaultdict(collections.Counter)
    for category, _relative, _line, symbol, _kind, group in rows:
        by_symbol[(group, symbol)][category] += 1
        totals[category] += 1
    header = f"{'group':<13}{'symbol':<26}{'api':>5}" + "".join(f"{c:>10}" for c in CATEGORY_ORDER) + f"{'total':>8}"
    out.append(header)
    for group, symbol in sorted(by_symbol):
        counts = by_symbol[(group, symbol)]
        api = "yes" if symbol in evidence else "no"
        row = f"{group:<13}{symbol:<26}{api:>5}" + "".join(f"{counts[c]:>10}" for c in CATEGORY_ORDER)
        out.append(row + f"{sum(counts.values()):>8}")
    out.append(f"{'total':<44}" + "".join(f"{totals[c]:>10}" for c in CATEGORY_ORDER) + f"{sum(totals.values()):>8}")

    out += ["", *_public_subset(evidence, cite_lines=True)]
    for category in CATEGORY_ORDER:
        selected = [row for row in rows if row[0] == category]
        out += ["", f"[{category}] {len(selected)} uses"]
        for _cat, relative, line, symbol, kind, group in sorted(selected, key=lambda r: (r[1], r[2], r[3], r[4])):
            out.append(f"{relative}:{line}  {symbol}  ({group}, {kind})")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="regenerate PARAMZ_INVENTORY.txt")
    mode.add_argument("--check", action="store_true", help="fail if PARAMZ_INVENTORY.txt is stale")
    args = parser.parse_args(argv)

    current = build()
    if args.write:
        SNAPSHOT.write_text(current, encoding="utf-8")
        print(f"wrote {SNAPSHOT.name}")
        return 0
    if args.check:
        recorded = SNAPSHOT.read_text(encoding="utf-8") if SNAPSHOT.exists() else ""
        if recorded == current:
            print("PARAMZ_INVENTORY.txt is up to date")
            return 0
        diff = difflib.unified_diff(recorded.splitlines(), current.splitlines(), "recorded", "current", lineterm="")
        sys.stdout.write("\n".join(diff) + "\n")
        print("PARAMZ_INVENTORY.txt is stale; run scripts/paramz_inventory.py --write", file=sys.stderr)
        return 1
    sys.stdout.write(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
