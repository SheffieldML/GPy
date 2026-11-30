# Copyright (c) 2015, Max Zwiessele
# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
#
# CIP-0017 Phase 4f-2: GPy owns Pickleable. Moved from the vendored paramz
# package; ``_paramz/core/pickleable.py`` re-exports this class.


class Pickleable(object):
    """
    Make an object pickleable (See python doc 'pickling').

    This class allows for pickling support by Memento pattern.
    _getstate returns a memento of the class, which gets pickled.
    _setstate(<memento>) (re-)sets the state of the class to the memento
    """

    def __init__(self, *a, **kw):
        super(Pickleable, self).__init__()

    # ===========================================================================
    # Pickling operations
    # ===========================================================================
    def pickle(self, f, protocol=-1):
        """
        :param f: either filename or open file object to write to.
                  if it is an open buffer, you have to make sure to close
                  it properly.
        :param protocol: pickling protocol to use, python-pickle for details.
        """
        from ...util.deprecation import warn_deprecated_if_external

        warn_deprecated_if_external("pickleable-pickle")
        import pickle

        if isinstance(f, str):
            with open(f, "wb") as fh:
                pickle.dump(self, fh, protocol)
        else:
            pickle.dump(self, f, protocol)

    # ===========================================================================
    # copy and pickling
    # ===========================================================================
    def copy(self, memo=None, which=None):
        """
        Returns a (deep) copy of the current parameter handle.

        All connections to parents of the copy will be cut.

        :param dict memo: memo for deepcopy
        :param Parameterized which: parameterized object which started the copy process [default: self]
        """
        if memo is None:
            memo = {}
        import copy

        # the next part makes sure that we do not include parents in any form:
        parents = []
        if which is None:
            which = self
        which.traverse_parents(parents.append)  # collect parents
        for p in parents:
            if id(p) not in memo:
                memo[id(p)] = None  # set all parents to be None, so they will not be copied
        if id(self.gradient) not in memo:
            memo[id(self.gradient)] = None  # reset the gradient
        if id(self._fixes_) not in memo:
            memo[id(self._fixes_)] = None  # fixes have to be reset, as this is now highest parent
        copied = copy.deepcopy(self, memo)  # and start the copy
        copied._parent_index_ = None
        copied._trigger_params_changed()
        return copied

    def __deepcopy__(self, memo):
        s = self.__new__(self.__class__)  # fresh instance
        memo[id(self)] = s  # be sure to break all cycles --> self is already done
        import copy

        s.__setstate__(copy.deepcopy(self.__getstate__(), memo))  # standard copy
        return s

    def __getstate__(self):
        ignore_list = [
            "_param_array_",  # parameters get set from bottom to top
            "_gradient_array_",  # as well as gradients
            "_optimizer_copy_",
            "logger",
            "observers",
            "_fixes_",  # and fixes
            "cache",  # never pickle the cache
        ]
        dc = dict()
        for k, v in self.__dict__.items():
            if k not in ignore_list:
                dc[k] = v
        return dc

    def __setstate__(self, state):
        self.__dict__.update(state)
        from .lists_and_dicts import ObserverList
        from .caching import FunctionCache

        self.observers = ObserverList()
        self.cache = FunctionCache()
        self._setup_observers()
        self._optimizer_copy_transformed = False


_LEGACY_MODULE_MAP = {
    "paramz.param": "GPy.core.parameterization.param",
    "paramz.parameterized": "GPy.core.parameterization.parameterized",
    "paramz.transformations": "GPy.core.parameterization.transformations",
    "paramz.domains": "GPy.core.parameterization.domains",
    "paramz.caching": "GPy.core.parameterization.caching",
    "paramz.core.observable": "GPy.core.parameterization.observable",
    "paramz.core.observable_array": "GPy.core.parameterization.observable_array",
    "paramz.core.pickleable": "GPy.core.parameterization.pickleable",
    "paramz.core.lists_and_dicts": "GPy.core.parameterization.lists_and_dicts",
    "paramz.core.index_operations": "GPy.core.parameterization.index_operations",
    "paramz.core.parentable": "GPy.core.parameterization.parentable",
    "paramz.core.updateable": "GPy.core.parameterization.updateable",
    "paramz.core.gradcheckable": "GPy.core.parameterization.gradcheckable",
    "paramz.core.nameable": "GPy.core.parameterization.nameable",
    "paramz.core.indexable": "GPy.core.parameterization.indexable",
    "paramz.core.constrainable": "GPy.core.parameterization.constrainable",
    "paramz.core.parameter_core": "GPy.core.parameterization.parameter_core",
}

_VENDOR_CORE_PREFIX = "GPy.core.parameterization._paramz.core."
_VENDOR_PREFIX = "GPy.core.parameterization._paramz."


def _remap_legacy_module(module: str) -> str:
    """Map historical ``paramz.*`` and vendored ``_paramz.*`` paths to GPy modules."""
    if module in _LEGACY_MODULE_MAP:
        return _LEGACY_MODULE_MAP[module]
    if module.startswith(_VENDOR_CORE_PREFIX):
        return "GPy.core.parameterization." + module[len(_VENDOR_CORE_PREFIX) :]
    if module.startswith(_VENDOR_PREFIX):
        return "GPy.core.parameterization." + module[len(_VENDOR_PREFIX) :]
    return module


def load(file_or_path):
    """Load a pickled GPy model, remapping historical ``paramz`` / ``_paramz`` paths.

    Accepts either a filesystem path (``str`` / ``os.PathLike``) or an open binary
    file-like object. Implements the compatibility unpickler required by CIP-0017
    Phase 4h so pickles saved on 1.16 (``paramz.*``) and 1.20 (``_paramz.*`` or
    ``GPy.core.parameterization.*``) continue to load without the vendored package.
    """
    import os
    import pickle

    class _CompatUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            return super().find_class(_remap_legacy_module(module), name)

    if isinstance(file_or_path, (str, os.PathLike)):
        with open(file_or_path, "rb") as fh:
            return _CompatUnpickler(fh, encoding="latin1").load()
    return _CompatUnpickler(file_or_path, encoding="latin1").load()


__all__ = ["Pickleable", "load"]
