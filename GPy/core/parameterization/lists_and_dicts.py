# Copyright (c) 2015, Max Zwiessele
# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
#
# CIP-0017 Phase 4f-2: GPy owns lists_and_dicts. Moved from the vendored
# paramz package; ``_paramz/core/lists_and_dicts.py`` re-exports these classes.

from collections import defaultdict
import weakref


def intarray_default_factory():
    import numpy as np

    return np.array([], dtype=np.int64)


class IntArrayDict(defaultdict):
    def __init__(self, default_factory=None):
        """
        Default will be self._default, if not set otherwise
        """
        defaultdict.__init__(self, intarray_default_factory)


class ArrayList(list):
    """
    List to store ndarray-likes in.
    It will look for 'is' instead of calling __eq__ on each element.
    """

    def __contains__(self, other):
        for el in self:
            if el is other:
                return True
        return False

    def index(self, item):
        index = 0
        for el in self:
            if el is item:
                return index
            index += 1
        raise ValueError("{} is not in list".format(item))


class ObserverList(object):
    """
    A list which contains the observables.
    It only holds weak references to observers, such that unbound
    observers dont dangle in memory.
    """

    def __init__(self):
        self._poc = []

    def __getitem__(self, ind):
        p, o, c = self._poc[ind]
        return p, o(), c

    def remove(self, priority, observer, callble):
        """
        Remove one observer, which had priority and callble.
        """
        self.flush()
        for i in range(len(self) - 1, -1, -1):
            p, o, c = self[i]
            if priority == p and observer == o and callble == c:
                del self._poc[i]

    def __repr__(self):
        return self._poc.__repr__()

    def add(self, priority, observer, callble):
        """
        Add an observer with priority and callble
        """
        ins = 0
        for pr, _, _ in self:
            if priority > pr:
                break
            ins += 1
        self._poc.insert(ins, (priority, weakref.ref(observer), callble))

    def __str__(self):
        from .observable_array import ObsAr

        ret = []
        curr_p = None
        pre = ""

        def frmt(o):
            if isinstance(o, ObsAr):
                return "ObsArr <{}>".format(hex(id(o)))
            elif hasattr(o, "hierarchy_name"):
                return "{}".format(o.hierarchy_name())
            else:
                return repr(o)

        for p, o, c in self:
            curr = ""
            if curr_p != p:
                pre = "{!s}: ".format(p)
                curr_pre = pre
            else:
                curr_pre = " " * len(pre)
            curr_p = p
            curr += curr_pre

            ret.append(curr + ", ".join([frmt(o), str(c)]))
        return "\n".join(ret)

    def flush(self):
        """
        Make sure all weak references, which point to nothing are flushed (deleted)
        """
        self._poc = [(p, o, c) for p, o, c in self._poc if o() is not None]

    def __iter__(self):
        self.flush()
        for p, o, c in self._poc:
            yield p, o(), c

    def __len__(self):
        self.flush()
        return self._poc.__len__()


__all__ = [
    "intarray_default_factory",
    "IntArrayDict",
    "ArrayList",
    "ObserverList",
]
