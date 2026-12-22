#!/usr/bin/env python3
"""Run downstream suites under baseline vs candidate GPy; report new failures only.

This is a Phase 1 harness. It clones each package once, installs baseline GPy,
runs tests, then reinstalls candidate GPy and re-runs. Nodeids that pass under
the baseline and fail under the candidate are regressions.

Requires network, git, and a writable work directory. Not for everyday PR CI.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


NODE_RE = re.compile(r"^(?P<node>\S+)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)", re.M)


def _load_packages(path: Path) -> list[dict]:
    data = tomllib.loads(path.read_text())
    return list(data.get("packages") or [])


def _run(
    cmd: list[str], *, cwd: Path | None = None, env: dict | None = None, timeout: int = 1800
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _pytest_nodeids(output: str) -> dict[str, str]:
    """Map nodeid -> outcome from pytest -v style lines (best-effort)."""
    out = {}
    for m in NODE_RE.finditer(output):
        out[m.group("node")] = m.group(0).rsplit(None, 1)[-1]
    # Fallback: collect FAILED lines from summary
    for line in output.splitlines():
        if " FAILED" in line or line.endswith("FAILED"):
            node = line.split()[0]
            out.setdefault(node, "FAILED")
        if " PASSED" in line or line.endswith("PASSED"):
            node = line.split()[0]
            out.setdefault(node, "PASSED")
    return out


def _pytest_command(py: str, pkg: dict) -> list[str]:
    """Verbose pytest invocation; the package's own -q/-v flags would cancel ours out."""
    extra = [a for a in shlex.split(pkg.get("test", "pytest"))[1:] if a not in {"-q", "-qq", "-v", "-vv"}]
    return [py, "-m", "pytest", "-v", "--tb=no", *extra]


def _check(r: subprocess.CompletedProcess, what: str) -> None:
    """Fail loudly: a failed install must not look like a clean run."""
    if r.returncode != 0:
        tail = (r.stdout + r.stderr).strip().splitlines()[-5:]
        raise RuntimeError(f"{what} failed (exit {r.returncode}): " + " | ".join(tail))


def _clone(repo: str, ref: str, dest: Path) -> None:
    _run(["git", "clone", "--depth", "1", repo, str(dest)], timeout=600).check_returncode()
    if ref:
        r = _run(["git", "fetch", "--depth", "1", "origin", ref], cwd=dest, timeout=600)
        if r.returncode == 0:
            _run(["git", "checkout", ref], cwd=dest, timeout=120).check_returncode()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packages", type=Path, required=True)
    p.add_argument("--baseline", required=True, help="pip requirement for baseline GPy, e.g. GPy==1.15.0")
    p.add_argument("--candidate", required=True, help="pip requirement for candidate, e.g. . or path")
    p.add_argument("--work", type=Path, default=None)
    p.add_argument("--only", action="append", default=[], help="Restrict to package name(s)")
    args = p.parse_args(argv)

    packages = _load_packages(args.packages)
    if args.only:
        packages = [x for x in packages if x["name"] in set(args.only)]

    work = Path(args.work or tempfile.mkdtemp(prefix="gpy-rv-down-"))
    work.mkdir(parents=True, exist_ok=True)
    report = {"baseline": args.baseline, "candidate": args.candidate, "packages": []}
    regressions = 0

    for pkg in packages:
        name = pkg["name"]
        dest = work / name
        entry = {"name": name, "tier": pkg.get("tier"), "new_failures": []}
        print(f"=== {name} ===", flush=True)
        try:
            if not dest.exists():
                _clone(pkg["repo"], pkg.get("ref") or "", dest)
            # Baseline env
            be = work / f"venv-{name}-base"
            if not be.exists():
                _run([sys.executable, "-m", "venv", str(be)], timeout=120).check_returncode()
            pip = str(be / "bin" / "pip")
            py = str(be / "bin" / "python")
            _check(_run([pip, "install", "-U", "pip", "pytest"], cwd=dest, timeout=600), "pip/pytest install")
            _check(_run([pip, "install", args.baseline], cwd=dest, timeout=600), "baseline GPy install")
            for part in pkg.get("install", "pip install -e .").split("&&"):
                part = part.strip()
                if part.startswith("pip "):
                    _check(
                        _run([pip, *shlex.split(part)[1:]], cwd=dest, timeout=int(pkg.get("timeout_seconds", 1800))),
                        f"package install ({part})",
                    )
            # The package install may pull its own GPy; pin the baseline back.
            _check(
                _run([pip, "install", "--force-reinstall", "--no-deps", args.baseline], cwd=dest, timeout=600),
                "baseline GPy pin",
            )
            base = _run(
                _pytest_command(py, pkg),
                cwd=dest,
                timeout=int(pkg.get("timeout_seconds", 1800)),
            )
            # Candidate: reinstall GPy only
            _check(
                _run([pip, "install", "--force-reinstall", "--no-deps", args.candidate], cwd=dest, timeout=600),
                "candidate GPy install",
            )
            cand = _run(
                _pytest_command(py, pkg),
                cwd=dest,
                timeout=int(pkg.get("timeout_seconds", 1800)),
            )
            b_ids, c_ids = _pytest_nodeids(base.stdout + base.stderr), _pytest_nodeids(cand.stdout + cand.stderr)
            n_pass = sum(1 for o in b_ids.values() if o == "PASSED")
            entry["baseline_passed"] = n_pass
            entry["candidate_passed"] = sum(1 for o in c_ids.values() if o == "PASSED")
            if n_pass == 0:
                raise RuntimeError(
                    f"baseline passed no tests (exit {base.returncode}); the comparison would be vacuous. "
                    + " | ".join((base.stdout + base.stderr).strip().splitlines()[-3:])
                )
            known = set(pkg.get("known_failures") or [])
            for node, bout in b_ids.items():
                if bout != "PASSED":
                    continue
                cout = c_ids.get(node)
                if cout in {"FAILED", "ERROR"} and node not in known:
                    entry["new_failures"].append(node)
                    regressions += 1
            entry["baseline_returncode"] = base.returncode
            entry["candidate_returncode"] = cand.returncode
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  error: {entry['error']}", flush=True)
        report["packages"].append(entry)
        print(f"  new failures: {len(entry['new_failures'])}", flush=True)

    out = work / "downstream-report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    errored = [e["name"] for e in report["packages"] if e.get("error")]
    print(f"wrote {out}; {regressions} new failure(s); {len(errored)} package(s) with errors {errored}")
    if regressions:
        return 1
    return 2 if errored else 0


if __name__ == "__main__":
    raise SystemExit(main())
