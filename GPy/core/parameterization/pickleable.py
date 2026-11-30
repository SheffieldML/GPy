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


__all__ = ["Pickleable"]
