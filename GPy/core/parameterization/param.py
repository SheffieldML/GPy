# Copyright (c) 2014, Max Zwiessele
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from paramz import Param
from .parameter_tree import ParameterTreeInvalidation
from .priorizable import Priorizable


class Param(ParameterTreeInvalidation, Param, Priorizable):
    pass
