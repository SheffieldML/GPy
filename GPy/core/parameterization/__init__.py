"""
Introduction
^^^^^^^^^^^^

Extends the functionality of the vendored paramz core (CIP-000F Stage 4) to
support parameterization of priors (:py:class:`GPy.core.parameterization.priors`).

.. inheritance-diagram:: GPy.core.parameterization.priors
   :top-classes: paramz.core.parameter_core.Parameterizable
"""


# Copyright (c) 2012-2014, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

# CIP-000F Stage 4: install vendored paramz aliases before any ``import paramz``.
from . import _paramz_bootstrap  # noqa: F401

from .param import Param
from .parameterized import Parameterized, ParametersChangedMeta
from . import transformations
from . import caching
from . import domains
from .caching import Cache_this, Cacher
from .domains import _NEGATIVE, _POSITIVE, _REAL

# CIP-0017 Phase 4f-2 / 4f-3 / 4f-4: GPy owns parameterization infrastructure.
from . import index_operations, lists_and_dicts, observable, observable_array
from .pickleable import Pickleable
from .observable_array import ObsAr

# Remaining vendored paramz façade symbols (deprecated in 5a, removed in 5b).
from paramz import Model as ParamzModel

# CIP-001F: user access to the vendored paramz modules warns (every vendored module is loaded by now).
_paramz_bootstrap.install_user_access_warnings()


def paramz_load(file_or_path):
    """Deprecated compatibility wrapper for loading pickled models; use :func:`GPy.load`."""
    from ...util.deprecation import warn_deprecated

    warn_deprecated("paramz-load")
    from .pickleable import load

    return load(file_or_path)


__all__ = [
    "Param",
    "Parameterized",
    "transformations",
    "caching",
    "domains",
    "Cache_this",
    "Cacher",
    "_NEGATIVE",
    "_POSITIVE",
    "_REAL",
    "lists_and_dicts",
    "index_operations",
    "observable_array",
    "observable",
    "Pickleable",
    "ParametersChangedMeta",
    "ObsAr",
    "ParamzModel",
    "paramz_load",
]
