# Copyright (c) 2015, Max Zwiessele
# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
#
# CIP-0017 Phase 4f-3: implementation moved to GPy/core/parameterization/index_operations.py.
# Re-exported here so historical paramz.core.* imports and pickles keep resolving.

from ...index_operations import (  # noqa: F401
    ParameterIndexOperations,
    ParameterIndexOperationsView,
    combine_indices,
    extract_properties_to_index,
    index_empty,
    remove_indices,
)
