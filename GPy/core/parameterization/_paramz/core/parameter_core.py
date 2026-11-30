# Copyright (c) 2015, Max Zwiessele
# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
#
# CIP-0017 Phase 4f-3: implementation moved to GPy/core/parameterization/parameter_core.py.
# Re-exported here so historical paramz.core.* imports and pickles keep resolving.

from ...parameter_core import (  # noqa: F401
    OptimizationHandlable,
    Parameterizable,
    adjust_name_for_printing,
)
