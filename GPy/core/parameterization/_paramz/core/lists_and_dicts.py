# Copyright (c) 2015, Max Zwiessele
# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
#
# CIP-0017 Phase 4f-2: implementation moved to
# ``GPy.core.parameterization.lists_and_dicts``. This module keeps historical
# ``paramz.core.lists_and_dicts`` imports and pickles resolving to the same classes.

from ...lists_and_dicts import (  # noqa: F401
    ArrayList,
    IntArrayDict,
    ObserverList,
    intarray_default_factory,
)
