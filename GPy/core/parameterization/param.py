# Copyright (c) 2014, Max Zwiessele
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np
from paramz import Param
from .priorizable import Priorizable


class UnconstrainMixin:
    """
    In paramz ``unconstrain`` does not mark the optimiser's copy of the parameters as out of date, so it kept the
    values of the old transformation.
    """

    def unconstrain(self, *transforms):
        removed = super().unconstrain(*transforms)
        node = self
        while node is not None:
            node._optimizer_copy_transformed = False  # made again when optimizer_array is next used
            node = node._parent_
        return removed


class UpdatesOffMixin:
    """
    Keeps values that are set while updates are off.

    In paramz a ``Param`` and the ``param_array`` of its parents are separate memory. The observers that copy values
    from a ``Param`` to its parents do not run while updates are off, so the old values came back when updates were
    switched on.
    """

    # Set when a value changes while updates are off, until the next update.
    _changed_while_off_ = False

    def trigger_update(self, trigger_parent=True):
        if not self.update_model():
            self._sync_while_updates_off()
        super().trigger_update(trigger_parent)

    def _trigger_params_changed(self, trigger_parent=True):
        self._changed_while_off_ = False
        self._sync_params_to_children()
        for p in self.parameters:
            # paramz skips fixed parts, also if they were given new values while updates were off.
            if p.is_fixed and getattr(p, "_changed_while_off_", False):
                p._trigger_params_changed(trigger_parent=False)
        super()._trigger_params_changed(trigger_parent)

    def _sync_while_updates_off(self):
        """
        Copy values written to ``param_array`` into the leaves, without an update.

        Without this a leaf keeps its old values until updates are switched on, and changing a part of it would bring
        the other old values back.
        """
        values = self.__dict__.get("_param_array_")
        if (
            values is None
            or values.size != self.size
            or getattr(self, "_in_init_", False)
            or not getattr(self._highest_parent_, "_model_initialized_", False)
        ):
            return  # param_array does not hold the values yet

        offset = 0
        for leaf in self.flattened_parameters:
            new = values[offset : offset + leaf.size].reshape(leaf.shape)
            offset += leaf.size
            if not np.array_equal(leaf.values, new):
                np.ndarray.__setitem__(leaf, Ellipsis, new)
                _sync_to_parents(leaf)


def _sync_to_parents(param):
    """Copy the values of ``param`` into every parent, without notifying any observer."""
    child = param._original_
    if child is None:  # a bare view, not a parameter of a model
        return
    child._changed_while_off_ = True
    parent = child._parent_
    while parent is not None:
        parent._sync_from_child(child)
        parent._changed_while_off_ = True
        parent._optimizer_copy_transformed = False
        child, parent = parent, parent._parent_


class Param(UnconstrainMixin, UpdatesOffMixin, Param, Priorizable):
    def notify_observers(self, which=None, min_priority=None):
        # The observers also copy the new values into the parents, and do not run while updates are off.
        if not self._update_on:
            _sync_to_parents(self)
        super().notify_observers(which=which, min_priority=min_priority)
