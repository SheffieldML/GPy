"""Tests of files that are in the repository but not in an installed package."""

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# Not the file under test, so that a test fails if its file is removed from the repository
IN_CHECKOUT = (REPO / ".github").is_dir()
NOT_IN_CHECKOUT = "needs the repository, not an installed package"

needs_checkout = pytest.mark.skipif(not IN_CHECKOUT, reason=NOT_IN_CHECKOUT)
