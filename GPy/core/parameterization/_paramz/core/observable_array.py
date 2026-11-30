# Copyright (c) 2015, Max Zwiessele
# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
#
# CIP-0017 Phase 4f-2: implementation moved to
# ``GPy.core.parameterization.observable_array``. This module keeps historical
# ``paramz.core.observable_array.ObsAr`` imports and pickles resolving to the same class.

from ...observable_array import ObsAr  # noqa: F401
