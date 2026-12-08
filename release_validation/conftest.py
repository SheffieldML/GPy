"""Shared fixtures / markers for the release validation track (CIP-001D)."""

from __future__ import annotations

from pathlib import Path

import pytest

RV_ROOT = Path(__file__).resolve().parent
IDIOM_SCRIPTS = RV_ROOT / "idioms" / "scripts"
IDIOM_BASELINES = RV_ROOT / "idioms" / "baselines"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "release: release-time compatibility suite (CIP-001D); not for everyday PR CI",
    )


def pytest_addoption(parser):
    group = parser.getgroup("release_validation")
    group.addoption(
        "--rv-baseline",
        default="1.15.0",
        help="Baseline release id under idioms/baselines/ (default: 1.15.0)",
    )
    group.addoption(
        "--rv-warnings-as-errors",
        action="store_true",
        default=False,
        help="Treat new warning categories as failures (after allowing expected ones)",
    )


@pytest.fixture
def rv_baseline_id(request) -> str:
    return request.config.getoption("--rv-baseline")


@pytest.fixture
def rv_warnings_as_errors(request) -> bool:
    return bool(request.config.getoption("--rv-warnings-as-errors"))
