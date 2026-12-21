# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
"""CIP-000F Stage 4: register vendored paramz under the historical ``paramz`` names.

Import this module before any ``import paramz`` so pickle paths and the
parameterization façade resolve to :mod:`GPy.core.parameterization._paramz`.
Always prefers the in-tree vendor over a site-packages ``paramz``.
"""

from __future__ import annotations

import sys
from types import ModuleType


def install_paramz_aliases() -> ModuleType:
    """Place vendored paramz on ``sys.modules`` under the ``paramz`` names."""
    from . import _paramz as vendor

    sys.modules["paramz"] = vendor
    _alias_submodules(vendor)
    return vendor


def _alias_submodules(vendor: ModuleType) -> None:
    mapping = {
        "paramz.caching": "caching",
        "paramz.domains": "domains",
        "paramz.transformations": "transformations",
        "paramz.parameterized": "parameterized",
        "paramz.param": "param",
        "paramz.model": "model",
        "paramz.util": "util",
        "paramz.optimization": "optimization",
        "paramz.core": "core",
    }
    for mod_name, attr in mapping.items():
        try:
            sub = __import__(
                "GPy.core.parameterization._paramz." + attr,
                fromlist=["*"],
            )
        except ImportError:
            sub = getattr(vendor, attr, None)
            if sub is None:
                continue
        sys.modules[mod_name] = sub

    core = sys.modules.get("paramz.core")
    if core is None:
        return
    for leaf in (
        "observable",
        "observable_array",
        "lists_and_dicts",
        "index_operations",
        "pickleable",
        "parameter_core",
        "constrainable",
        "gradcheckable",
        "indexable",
        "nameable",
        "parentable",
        "updateable",
    ):
        key = "paramz.core." + leaf
        try:
            sys.modules[key] = __import__(
                "GPy.core.parameterization._paramz.core." + leaf,
                fromlist=["*"],
            )
        except ImportError:
            if hasattr(core, leaf):
                sys.modules[key] = getattr(core, leaf)


_VENDOR_PREFIX = "GPy.core.parameterization._paramz"


class _WarnOnUserAccess(ModuleType):
    """Module class that warns when code outside GPy reads a vendored paramz attribute.

    The vendored copy is registered as ``sys.modules["paramz"]``, so a script
    written against upstream paramz runs on it silently. Reading any
    non-dunder attribute from a frame outside the ``GPy`` package (tests
    included) emits the ``paramz-module`` ``FutureWarning`` (CIP-001F,
    CIP-0017 Phase 5a). GPy's own modules, ``GPy.load`` and the import
    machinery stay silent. Swapping ``__class__`` keeps module identity, so
    ``paramz.X is GPy...X`` still holds.
    """

    def __getattribute__(self, name):
        value = ModuleType.__getattribute__(self, name)
        if name[:2] == "__" and name[-2:] == "__":
            return value
        depth = 1
        frame = sys._getframe(1)
        while True:
            module_name = frame.f_globals.get("__name__", "")
            if module_name.startswith("importlib") or module_name == "_frozen_importlib":
                frame = frame.f_back
                depth += 1
                if frame is None:
                    return value
                continue
            break
        if module_name == "GPy" or (module_name.startswith("GPy.") and not module_name.startswith("GPy.testing")):
            return value
        from GPy.util.deprecation import warn_deprecated

        warn_deprecated("paramz-module", stacklevel=depth + 1)
        return value


def install_user_access_warnings() -> None:
    """Make every loaded vendored paramz module warn on user attribute access."""
    for name, module in list(sys.modules.items()):
        is_vendored = name == _VENDOR_PREFIX or name.startswith(_VENDOR_PREFIX + ".")
        if is_vendored and type(module) is ModuleType:
            module.__class__ = _WarnOnUserAccess


install_paramz_aliases()
