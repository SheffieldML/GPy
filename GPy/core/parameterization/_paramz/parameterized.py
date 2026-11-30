# Copyright (c) 2015, Max Zwiessele
# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
#
# CIP-0017 Phase 4f-4: implementation moved to GPy/core/parameterization/parameterized.py.
# Re-exported here so historical paramz.parameterized imports and pickles keep resolving.

from ..parameterized import (  # noqa: F401
    Parameterized,
    ParametersChangedMeta,
)
