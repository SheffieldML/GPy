"""The downstream runner must fail loudly instead of reporting a vacuous clean run (CIP-001F)."""

import shlex
import subprocess

import pytest

from release_validation.downstream.run_downstream import _check, _pytest_command, _pytest_nodeids

pytestmark = pytest.mark.release


def _proc(code: int, out: str = "", err: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=code, stdout=out, stderr=err)


def test_failed_install_raises_with_the_tail_of_the_output():
    with pytest.raises(RuntimeError, match="package install"):
        _check(_proc(1, err="ERROR: invalid requirement\n"), "package install")


def test_successful_step_passes_silently():
    _check(_proc(0), "anything")


def test_quoted_extras_survive_splitting():
    """str.split left the quotes in ``'.[test]'`` and pip rejected the requirement."""
    assert shlex.split("pip install -e '.[test]'")[1:] == ["install", "-e", ".[test]"]


def test_collection_error_yields_no_passed_ids():
    out = "ERROR collecting tests/foo.py\n!!! Interrupted: 1 error during collection !!!\n"
    assert not [n for n, o in _pytest_nodeids(out).items() if o == "PASSED"]


def test_package_quiet_flags_do_not_cancel_verbose_output():
    """-v plus the package's -q gave no per-test lines, so every comparison was vacuous."""
    cmd = _pytest_command("py", {"test": "pytest -q tests -x"})
    assert "-q" not in cmd and "-v" in cmd and cmd[-2:] == ["tests", "-x"]
