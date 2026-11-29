# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

"""Immutable parameter tree (CIP-0017, Phase 1).

The tree mirrors a paramz model. Each parameter array becomes a :class:`Leaf`
that holds its values and its constraints as plain data. Each
:class:`Parameterized` object becomes a :class:`Node` holding its children in
paramz order. Nothing in this module mutates the model.

:meth:`ParameterTree.flatten` reproduces the optimiser vector that paramz
exposes as ``optimizer_array``. Phase 1 checks this equality bit-for-bit on
untied models.

Ties (CIP-0017 Phase 3b) will add an alias map. Phase 1 keeps the map empty
and refuses a non-empty one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import MappingProxyType
from collections.abc import Mapping
from typing import Optional, Union

import numpy as np
from paramz import Param as _ParamzParam
from paramz.core.parameter_core import OptimizationHandlable
from paramz.transformations import __fixed__


def _readonly(array):
    array = np.asarray(array)
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class Leaf:
    """One parameter array, stored flat in C order.

    ``transforms`` holds ``(transformation, local_indices)`` pairs for every
    constraint except fixing, in paramz order. ``fixed`` is a boolean mask over
    the flat values. ``priors`` holds ``(prior, local_indices)`` pairs (CIP-0017
    Phase 3).
    """

    name: str
    shape: tuple[int, ...]
    values: np.ndarray
    transforms: tuple[tuple[object, np.ndarray], ...]
    fixed: np.ndarray
    priors: tuple[tuple[object, np.ndarray], ...] = ()

    @property
    def size(self) -> int:
        return self.values.size


@dataclass(frozen=True)
class Node:
    """A :class:`Parameterized` object and its children in paramz order."""

    name: str
    children: tuple[Union["Node", Leaf], ...]


def _leaf(param) -> Leaf:
    values = np.array(param.values, copy=True).ravel()
    fixed = np.zeros(values.size, dtype=bool)
    transforms = []
    for transformation, indices in param.constraints.items():
        indices = np.asarray(indices, dtype=int)
        if isinstance(transformation, str) and transformation == __fixed__:
            fixed[indices] = True
        else:
            transforms.append((transformation, _readonly(indices.copy())))
    priors = tuple((prior, _readonly(np.asarray(indices, dtype=int).copy())) for prior, indices in param.priors.items())
    return Leaf(
        name=param.hierarchy_name(),
        shape=tuple(np.shape(param.values)),
        values=_readonly(values),
        transforms=tuple(transforms),
        fixed=_readonly(fixed),
        priors=priors,
    )


def _build(node) -> Union[Node, Leaf]:
    if isinstance(node, _ParamzParam):
        return _leaf(node)
    return Node(
        name=node.hierarchy_name(),
        children=tuple(_build(child) for child in node.parameters),
    )


def _iter_leaves(node):
    if isinstance(node, Leaf):
        yield node
        return
    for child in node.children:
        yield from _iter_leaves(child)


class ParameterTree:
    """Immutable view of a model's parameters, built from its paramz state.

    Build one with :meth:`from_model`. Values are copied, so later changes to
    the model do not reach the tree.
    """

    __slots__ = ("_root", "_leaves", "_aliases")

    def __init__(self, root: Node, aliases: Optional[Mapping[str, str]] = None):
        aliases = dict(aliases or {})
        if aliases:
            raise NotImplementedError("parameter ties arrive in CIP-0017 Phase 3b; the alias map must be empty")
        self._root = root
        self._leaves = tuple(_iter_leaves(root))
        names = [leaf.name for leaf in self._leaves]
        if len(set(names)) != len(names):
            raise ValueError("parameter names must be unique within a tree")
        self._aliases = MappingProxyType(aliases)

    @classmethod
    def from_model(cls, model) -> "ParameterTree":
        """Snapshot the parameters of ``model`` (a paramz ``Parameterized``)."""
        return cls(_build(model))

    @property
    def root(self) -> Node:
        return self._root

    @property
    def leaves(self) -> tuple[Leaf, ...]:
        """Leaves in flat (optimiser) order, including fixed entries."""
        return self._leaves

    @property
    def aliases(self) -> Mapping[str, str]:
        return self._aliases

    @property
    def size(self) -> int:
        """Number of entries, including fixed ones."""
        return sum(leaf.size for leaf in self._leaves)

    def _free_mask(self) -> np.ndarray:
        if not self._leaves:
            return np.zeros(0, dtype=bool)
        return np.concatenate([~leaf.fixed for leaf in self._leaves])

    def unconstrained(self) -> np.ndarray:
        """Every entry in the unconstrained space, fixed entries included."""
        parts = []
        for leaf in self._leaves:
            unconstrained = leaf.values.copy()
            for transformation, indices in leaf.transforms:
                # Same expression as paramz's optimizer_array getter.
                unconstrained[indices] = transformation.finv(leaf.values[indices])
            parts.append(unconstrained)
        if not parts:
            return np.zeros(0)
        return np.concatenate(parts)

    def flatten(self) -> np.ndarray:
        """The optimiser vector: unconstrained, fixed entries removed."""
        return self.unconstrained()[self._free_mask()]

    def _constrained_flat(self, vector=None) -> list:
        """Flat constrained values per leaf, in leaf order.

        ``vector=None`` gives the tree's own values. Otherwise ``vector`` is an
        optimiser vector: fixed entries keep their values and the transforms map
        the rest. The tree is not changed.
        """
        if vector is None:
            return [leaf.values for leaf in self._leaves]
        vector = np.asarray(vector)
        free = self._free_mask()
        if vector.shape != (int(free.sum()),):
            raise ValueError(f"expected a vector of length {int(free.sum())}, got shape {vector.shape}")
        full = self.unconstrained()
        full[free] = vector
        out = []
        offset = 0
        for leaf in self._leaves:
            segment = full[offset : offset + leaf.size]
            offset += leaf.size
            values = segment.copy()
            for transformation, indices in leaf.transforms:
                values[indices] = transformation.f(segment[indices])
            values[leaf.fixed] = leaf.values[leaf.fixed]
            out.append(values)
        return out

    def unflatten(self, vector) -> dict:
        """Constrained values for each leaf, keyed by name, from an optimiser vector.

        Fixed entries keep their current values. The tree itself is not changed.
        """
        return {
            leaf.name: values.reshape(leaf.shape)
            for leaf, values in zip(self._leaves, self._constrained_flat(vector), strict=True)
        }

    def log_prior(self, vector=None) -> float:
        """Log prior density, including the log Jacobian of each transform on a priored entry.

        Evaluated at the tree's own values, or at the constrained values of an
        optimiser ``vector``. The convention is paramz's ``log_prior``.
        """
        total = 0.0
        for leaf, values in zip(self._leaves, self._constrained_flat(vector), strict=True):
            priored = np.zeros(leaf.size, dtype=bool)
            for prior, indices in leaf.priors:
                total += prior.lnpdf(values[indices]).sum()
                priored[indices] = True
            for transformation, indices in leaf.transforms:
                # One element at a time, as paramz does: some transforms return a scalar
                # fallback for array input.
                for index in indices[priored[indices]]:
                    total += transformation.log_jacobian(values[index])
        return total

    def log_prior_gradient(self, vector=None) -> np.ndarray:
        """Gradient of :meth:`log_prior` with respect to each constrained value.

        Fixed entries are included, in leaf order. As in paramz's
        ``_log_prior_gradients``, the transform's chain rule is applied
        afterwards, by :meth:`transform_gradients`.
        """
        parts = []
        for leaf, values in zip(self._leaves, self._constrained_flat(vector), strict=True):
            grad = np.zeros(leaf.size)
            priored = np.zeros(leaf.size, dtype=bool)
            for prior, indices in leaf.priors:
                grad[indices] = prior.lnpdf_grad(values[indices])
                priored[indices] = True
            for transformation, indices in leaf.transforms:
                for index in indices[priored[indices]]:
                    grad[index] += transformation.log_jacobian_grad(values[index])
            parts.append(grad)
        if not parts:
            return np.zeros(0)
        return np.concatenate(parts)

    def split(self, flat) -> tuple[np.ndarray, ...]:
        """Cut a flat vector, in leaf order and including fixed entries, into one segment per leaf."""
        flat = np.asarray(flat)
        if flat.shape != (self.size,):
            raise ValueError(f"expected a vector of length {self.size}, got shape {flat.shape}")
        bounds = np.cumsum([0] + [leaf.size for leaf in self._leaves])
        return tuple(flat[start:stop] for start, stop in zip(bounds[:-1], bounds[1:], strict=True))

    def transform_gradients(self, gradient) -> np.ndarray:
        """Chain rule from constrained-space gradients to the optimiser vector.

        ``gradient`` holds dL/d(value) for every entry, fixed ones included, in
        leaf order. For each leaf and each constraint, the constraint's
        ``gradfactor`` scales the entries it covers, as paramz's
        ``_transform_gradients`` does. Fixed entries are then dropped. The
        input is not modified.
        """
        segments = self.split(gradient)
        parts = []
        for leaf, segment in zip(self._leaves, segments, strict=True):
            scaled = np.array(segment, dtype=np.float64, copy=True)
            for transformation, indices in leaf.transforms:
                scaled[indices] = transformation.gradfactor(leaf.values[indices], scaled[indices])
            parts.append(scaled)
        if not parts:
            return np.zeros(0)
        return np.concatenate(parts)[self._free_mask()]


# CIP-0017 Phase 1: when set, every read of ``optimizer_array`` is compared with
# the parameter tree, bit-for-bit. Enabled in the test suite via the environment.
CHECK_PARAMETER_TREE = os.environ.get("GPY_CHECK_PARAMETER_TREE", "") == "1"

_PARAMZ_OPTIMIZER_ARRAY = OptimizationHandlable.optimizer_array
# Reference for the Phase 2 tests. The optimiser still calls paramz's method until
# Phase 4, because building a tree per call slows small models (see the CIP).
_PARAMZ_TRANSFORM_GRADIENTS = OptimizationHandlable._transform_gradients


class ParameterTreeMixin:
    """Adds a cached :attr:`parameter_tree` to paramz models and parameterized objects.

    Place this first in the bases, so that its ``optimizer_array`` property
    takes precedence over paramz's. The tree is built on each access; see
    :attr:`parameter_tree`.
    """

    @property
    def parameter_tree(self) -> ParameterTree:
        """A fresh snapshot of this object's parameters.

        Not cached. ``_cache_version`` is not a sound cache key: GP and sparse GP
        override ``parameters_changed`` without calling ``super``, so the version
        does not move when their parameters change. The facade benchmark
        (``scripts/parameter_tree_facade_bench.py``) measures the cost of building.
        """
        return ParameterTree.from_model(self)

    @property
    def optimizer_array(self):
        values = _PARAMZ_OPTIMIZER_ARRAY.fget(self)
        # Skip the check while paramz is still constructing the object.
        if CHECK_PARAMETER_TREE and self.__dict__.get("_param_array_") is not None:
            expected = self.parameter_tree.flatten()
            if expected.tobytes() != np.asarray(values).tobytes():
                raise AssertionError(
                    f"parameter tree disagrees with optimizer_array on "
                    f"{self.hierarchy_name()}: {expected!r} != {values!r}"
                )
        return values

    @optimizer_array.setter
    def optimizer_array(self, p):
        _PARAMZ_OPTIMIZER_ARRAY.fset(self, p)
