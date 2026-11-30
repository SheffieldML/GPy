# Copyright (c) 2015, Max Zwiessele
# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
#
# CIP-0017 Phase 4f-4: implementation moved to GPy/core/parameterization/param.py.
# Re-exported here so historical paramz.param imports and pickles keep resolving.

from ..param import (  # noqa: F401
    Param,
    ParamConcatenation,
    __index_name__,
    __precision__,
    __print_threshold__,
)
