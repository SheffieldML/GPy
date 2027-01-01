# Copyright (c) 2014, Max Zwiessele
# Licensed under the BSD 3-clause license (see LICENSE.txt)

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


class Param(UnconstrainMixin, Param, Priorizable):
    pass
