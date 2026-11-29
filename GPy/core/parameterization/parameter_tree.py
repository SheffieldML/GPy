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

Ties (CIP-0017 Phase 3b) join names to a leaf through an alias map. A tied
group contributes one entry to the optimiser vector, takes the values, transform
and prior of its owner, and sums the gradients of its members. The tree stays
immutable: :meth:`ParameterTree.tie_to`, :meth:`ParameterTree.untie`,
:meth:`ParameterTree.fix` and :meth:`ParameterTree.unfix` return new trees.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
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


def _constraint_keys(leaf: Leaf) -> tuple:
    """Per entry, the transforms and priors that cover it, as comparable keys.

    Two leaves can be tied only if these keys agree entry by entry. ``str`` is
    used for transforms because ``Exponent`` and ``Logexp`` print the same, and
    ``Logistic`` prints its bounds.
    """
    transforms = [[] for _ in range(leaf.size)]
    for transformation, indices in leaf.transforms:
        for index in indices:
            transforms[index].append((type(transformation).__name__, str(transformation)))
    priors = [[] for _ in range(leaf.size)]
    for prior, indices in leaf.priors:
        for index in indices:
            priors[index].append((type(prior).__name__, repr(prior)))
    return tuple((tuple(sorted(t)), tuple(sorted(p))) for t, p in zip(transforms, priors, strict=True))


def _check_tie_compatible(owner: Leaf, member: Leaf) -> None:
    if owner.shape != member.shape:
        raise ValueError(
            f"cannot tie {member.name} (shape {member.shape}) to {owner.name} (shape {owner.shape}): the shapes differ"
        )
    if _constraint_keys(owner) != _constraint_keys(member):
        raise ValueError(
            f"cannot tie {member.name} to {owner.name}: their transforms or priors differ. "
            "Tied parameters must share one transform and prior."
        )


def _resolve_owners(index: dict, aliases: Mapping[str, str]) -> tuple:
    """For each leaf position, the position of the leaf whose values it uses.

    Chains are followed to their end. A chain that loops is a cycle and is refused.
    """
    owner = list(range(len(index)))
    for name, target in aliases.items():
        if name not in index:
            raise ValueError(f"tied name {name!r} is not a parameter leaf")
        if target not in index:
            raise ValueError(f"{name!r} is tied to {target!r}, which is not a parameter leaf")
        seen = {name}
        while target in aliases:
            if target in seen:
                raise ValueError(f"ties form a cycle through {target!r}")
            seen.add(target)
            target = aliases[target]
        owner[index[name]] = index[target]
    return tuple(owner)


def _map_leaves(node, function):
    if isinstance(node, Leaf):
        return function(node)
    return Node(name=node.name, children=tuple(_map_leaves(child, function) for child in node.children))


def _rebuild(root: Node, aliases: dict) -> "ParameterTree":
    return ParameterTree(root, aliases)


class ParameterTree:
    """Immutable view of a model's parameters, built from its paramz state.

    Build one with :meth:`from_model`. Values are copied, so later changes to
    the model do not reach the tree.

    ``aliases`` maps a tied name to the name it shares values with. Every
    leaf in a group uses its owner's values, transform and prior. Only the
    owner contributes to :meth:`flatten`, once, and fixing is the union over
    the group. Each member keeps its own stored values, so :meth:`untie`
    restores the tree exactly.
    """

    __slots__ = (
        "_root",
        "_leaves",
        "_aliases",
        "_owner",
        "_owned",
        "_effective",
        "_n_owned",
        "_gather",
        "_identity",
        "_free_index",
        "_plan",
        "_stored_values",
        "_offsets",
    )

    def __init__(self, root: Node, aliases: Optional[Mapping[str, str]] = None):
        self._root = root
        self._leaves = tuple(_iter_leaves(root))
        names = [leaf.name for leaf in self._leaves]
        if len(set(names)) != len(names):
            raise ValueError("parameter names must be unique within a tree")
        index = {name: position for position, name in enumerate(names)}
        self._owner = _resolve_owners(index, dict(aliases or {}))
        self._owned = tuple(position for position, owner in enumerate(self._owner) if owner == position)
        for position, owner in enumerate(self._owner):
            if owner != position:
                _check_tie_compatible(self._leaves[owner], self._leaves[position])
        self._aliases = MappingProxyType(
            {
                self._leaves[position].name: self._leaves[owner].name
                for position, owner in enumerate(self._owner)
                if owner != position
            }
        )
        self._effective = self._build_effective()
        self._build_gradient_plan()

    def _build_gradient_plan(self) -> None:
        """Precompute the index structure of :meth:`transform_gradients`.

        The tree is immutable, so the offsets, the owner-sum map, the free
        entries and each transform's targets are fixed once. Calling
        ``transform_gradients`` then does no per-call index construction.
        """
        offsets = np.cumsum([0] + [leaf.size for leaf in self._leaves]).astype(np.intp)
        self._offsets = offsets
        self._stored_values = _readonly(
            np.concatenate([leaf.values for leaf in self._leaves]) if self._leaves else np.zeros(0)
        )
        owned_start = {}
        total = 0
        for position in self._owned:
            owned_start[position] = total
            total += self._leaves[position].size
        self._n_owned = total
        if self._leaves:
            gather = np.concatenate(
                [
                    owned_start[owner] + np.arange(leaf.size)
                    for owner, leaf in zip(self._owner, self._leaves, strict=True)
                ]
            ).astype(np.intp)
        else:
            gather = np.zeros(0, dtype=np.intp)
        self._gather = _readonly(gather)
        self._identity = bool(gather.size == total and np.array_equal(gather, np.arange(total)))
        # Position in the stored vector of each owned entry, in owned order.
        owned_source = (
            np.concatenate(
                [offsets[position] + np.arange(self._leaves[position].size) for position in self._owned]
            ).astype(np.intp)
            if self._owned
            else np.zeros(0, dtype=np.intp)
        )
        plan = []
        free_parts = []
        for position in self._owned:
            leaf = self._effective[position]
            start = owned_start[position]
            free_parts.append(~np.asarray(leaf.fixed, dtype=bool))
            for transformation, indices in leaf.transforms:
                targets = start + np.arange(leaf.size)[indices]
                plan.append((_readonly(targets), transformation, _readonly(owned_source[targets])))
        free = np.concatenate(free_parts) if free_parts else np.zeros(0, dtype=bool)
        self._free_index = _readonly(np.flatnonzero(free))
        self._plan = tuple(plan)

    def _build_effective(self) -> tuple:
        """Each leaf as the optimiser sees it: owner's values and constraints, group's fixed mask."""
        if all(owner == position for position, owner in enumerate(self._owner)):
            return self._leaves
        group_fixed = {}
        for position, owner in enumerate(self._owner):
            mask = self._leaves[position].fixed
            group_fixed[owner] = mask.copy() if owner not in group_fixed else group_fixed[owner] | mask
        return tuple(
            replace(
                self._leaves[owner],
                name=self._leaves[position].name,
                fixed=_readonly(group_fixed[owner]),
            )
            for position, owner in enumerate(self._owner)
        )

    @classmethod
    def from_model(cls, model, aliases=None) -> "ParameterTree":
        """Snapshot the parameters of ``model`` (a paramz ``Parameterized``), with ``aliases`` as ties."""
        return cls(_build(model), aliases)

    def __reduce__(self):
        return (_rebuild, (self._root, dict(self._aliases)))

    @property
    def root(self) -> Node:
        return self._root

    @property
    def leaves(self) -> tuple[Leaf, ...]:
        """Leaves in flat (optimiser) order, including fixed entries and tied members."""
        return self._leaves

    @property
    def aliases(self) -> Mapping[str, str]:
        """Tied name to owner name, for members only."""
        return self._aliases

    @property
    def size(self) -> int:
        """Number of stored entries, including fixed ones and tied members."""
        return sum(leaf.size for leaf in self._leaves)

    def _leaf_position(self, name: str) -> int:
        for position, leaf in enumerate(self._leaves):
            if leaf.name == name:
                return position
        raise ValueError(f"{name!r} is not a parameter leaf; ties join single parameters, not groups or kernels")

    def _free_mask(self) -> np.ndarray:
        parts = [~self._effective[position].fixed for position in self._owned]
        if not parts:
            return np.zeros(0, dtype=bool)
        return np.concatenate(parts)

    def unconstrained(self, values=None) -> np.ndarray:
        """Every entry of each owner in the unconstrained space, fixed entries included.

        ``values`` is a constrained vector in the tree's layout; ``None`` uses the
        tree's own values.
        """
        values = self._stored_values if values is None else self._layout_values(values)
        parts = []
        for position in self._owned:
            leaf = self._effective[position]
            start = self._offsets[position]
            current = values[start : start + leaf.size]
            unconstrained = current.copy()
            for transformation, indices in leaf.transforms:
                # Same expression as paramz's optimizer_array getter.
                unconstrained[indices] = transformation.finv(current[indices])
            parts.append(unconstrained)
        if not parts:
            return np.zeros(0)
        return np.concatenate(parts)

    def flatten(self, values=None) -> np.ndarray:
        """The optimiser vector: one entry per owner, unconstrained, fixed entries removed.

        ``values=None`` uses the tree's own values. Pass ``param_array`` to read
        the current values of a held tree, which keeps its structure only.
        """
        return self.unconstrained(values)[self._free_mask()]

    def _layout_values(self, values) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.size,):
            raise ValueError(f"expected values of shape ({self.size},), got {values.shape}")
        return values

    def _constrained_flat(self, vector=None, values=None) -> list:
        """Flat constrained values per leaf position, in leaf order.

        ``vector=None`` gives the values: the tree's own, or ``values`` (the live
        ``param_array``) when given. Otherwise ``vector`` is an optimiser vector:
        fixed entries keep their current values and the transforms map the rest.
        Members receive their owner's values. The tree is not changed.
        """
        live = self._stored_values if values is None else self._layout_values(values)
        if vector is None:
            return [
                live[self._offsets[owner] : self._offsets[owner] + self._leaves[owner].size].copy()
                for owner in self._owner
            ]
        vector = np.asarray(vector)
        free = self._free_mask()
        if vector.shape != (int(free.sum()),):
            raise ValueError(f"expected a vector of length {int(free.sum())}, got shape {vector.shape}")
        full = self.unconstrained(values)
        full[free] = vector
        owner_values = {}
        offset = 0
        for position in self._owned:
            leaf = self._effective[position]
            segment = full[offset : offset + leaf.size]
            offset += leaf.size
            constrained = segment.copy()
            for transformation, indices in leaf.transforms:
                constrained[indices] = transformation.f(segment[indices])
            current = live[self._offsets[position] : self._offsets[position] + leaf.size]
            constrained[leaf.fixed] = current[leaf.fixed]
            owner_values[position] = constrained
        return [owner_values[owner].copy() for owner in self._owner]

    def unflatten(self, vector, values=None) -> dict:
        """Constrained values for each leaf, keyed by name, from an optimiser vector.

        Fixed entries keep their current values: the tree's own, or ``values``
        (the live ``param_array``) when given. The tree itself is not changed.
        """
        return {
            leaf.name: values_.reshape(leaf.shape)
            for leaf, values_ in zip(self._leaves, self._constrained_flat(vector, values), strict=True)
        }

    def log_prior(self, vector=None, values=None) -> float:
        """Log prior density, including the log Jacobian of each transform on a priored entry.

        Evaluated at the constrained values of an optimiser ``vector``, or else at
        ``values`` (the live ``param_array``), or else at the tree's own values.
        The convention is paramz's ``log_prior``. A tied group contributes its
        owner's prior once.
        """
        total = 0.0
        values_of = self._constrained_flat(vector, values)
        for position in self._owned:
            leaf = self._effective[position]
            values = values_of[position]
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

    def log_prior_gradient(self, vector=None, values=None) -> np.ndarray:
        """Gradient of :meth:`log_prior` with respect to each constrained value.

        Fixed entries and tied members are included, in leaf order; members
        are zero. Values are as for :meth:`log_prior`. As in paramz's
        ``_log_prior_gradients``, the transform's chain rule is applied
        afterwards, by :meth:`transform_gradients`.
        """
        parts = []
        values_of = self._constrained_flat(vector, values)
        for position, leaf in enumerate(self._leaves):
            grad = np.zeros(leaf.size)
            if self._owner[position] == position:
                effective = self._effective[position]
                values = values_of[position]
                priored = np.zeros(leaf.size, dtype=bool)
                for prior, indices in effective.priors:
                    grad[indices] = prior.lnpdf_grad(values[indices])
                    priored[indices] = True
                for transformation, indices in effective.transforms:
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

    def transform_gradients(self, gradient, values=None) -> np.ndarray:
        """Chain rule from constrained-space gradients to the optimiser vector.

        ``gradient`` holds dL/d(value) for every stored entry, fixed ones and
        tied members included, in leaf order. The gradients of a tied group are
        summed into its owner (the chain rule through the shared value). For each
        owner, the constraint's ``gradfactor`` scales the entries it covers, as
        paramz's ``_transform_gradients`` does. Fixed entries are then dropped.
        The input is not modified.

        ``values`` are the constrained values in leaf order, as the model's
        ``param_array`` holds them. ``None`` uses the values the tree was built
        with. Passing the live values lets a held tree serve every optimiser
        call: values change on each write, structure does not.
        """
        gradient = np.asarray(gradient, dtype=np.float64)
        if gradient.shape != (self.size,):
            raise ValueError(f"expected a vector of length {self.size}, got shape {gradient.shape}")
        if values is None:
            values = self._stored_values
        else:
            values = np.asarray(values, dtype=np.float64)
            if values.shape != (self.size,):
                raise ValueError(f"expected values of length {self.size}, got shape {values.shape}")
        if self._identity:
            # No ties: every entry is its own owner's, so no summation is needed.
            owned = np.array(gradient, dtype=np.float64, copy=True)
        else:
            owned = np.bincount(self._gather, weights=gradient, minlength=self._n_owned)
        for targets, transformation, sources in self._plan:
            owned[targets] = transformation.gradfactor(values[sources], owned[targets])
        return owned[self._free_index]

    def tie_to(self, name: str, target: str) -> "ParameterTree":
        """A new tree in which ``name`` joins the group of ``target``.

        Both names then use the values, transform and prior of ``target``'s group.
        ``name`` keeps its own stored values, so ``untie(name)`` restores this
        tree exactly. Raises ``ValueError`` for non-leaf names, shape mismatches,
        different transforms or priors, and names already tied together.
        """
        n = self._leaf_position(name)
        t = self._leaf_position(target)
        old_owner, new_owner = self._owner[n], self._owner[t]
        if old_owner == new_owner:
            raise ValueError(f"{name!r} and {target!r} are already tied together")
        _check_tie_compatible(self._leaves[new_owner], self._leaves[old_owner])
        aliases = dict(self._aliases)
        for position, owner in enumerate(self._owner):
            if owner == old_owner:
                aliases[self._leaves[position].name] = self._leaves[new_owner].name
        return ParameterTree(self._root, aliases)

    def untie(self, name: str) -> "ParameterTree":
        """A new tree in which ``name`` leaves its group and uses its own stored values.

        Only a member can be untied. A name that other names are tied to must
        stay the owner, because untying it would change the shared values of the
        others. Untie those names first.
        """
        position = self._leaf_position(name)
        if self._owner[position] != position:
            aliases = {key: value for key, value in self._aliases.items() if key != name}
            return ParameterTree(self._root, aliases)
        if any(owner == position and other != position for other, owner in enumerate(self._owner)):
            raise ValueError(f"{name!r} is the target of other ties; untie those names first")
        raise ValueError(f"{name!r} is not tied to anything")

    def fix(self, name: str, indices=None) -> "ParameterTree":
        """Fix entries of ``name`` (all, when ``indices`` is None) and of every name in its group."""
        return self._with_fixed(name, indices, True)

    def unfix(self, name: str, indices=None) -> "ParameterTree":
        """Unfix entries of ``name`` (all, when ``indices`` is None) and of every name in its group."""
        return self._with_fixed(name, indices, False)

    def _with_fixed(self, name, indices, value) -> "ParameterTree":
        position = self._leaf_position(name)
        owner = self._owner[position]
        group = {self._leaves[other].name for other, other_owner in enumerate(self._owner) if other_owner == owner}

        def update(leaf: Leaf) -> Leaf:
            if leaf.name not in group:
                return leaf
            fixed = np.array(leaf.fixed, copy=True)
            selected = np.arange(leaf.size) if indices is None else np.asarray(indices, dtype=int)
            fixed[selected] = value
            return replace(leaf, fixed=_readonly(fixed))

        return ParameterTree(_map_leaves(self._root, update), dict(self._aliases))


# CIP-0017 Phase 1: when set, every read of ``optimizer_array`` is compared with
# the parameter tree, bit-for-bit, and every optimiser gradient transform with
# paramz's. Enabled in the test suite via the environment.
CHECK_PARAMETER_TREE = os.environ.get("GPY_CHECK_PARAMETER_TREE", "") == "1"

_PARAMZ_OPTIMIZER_ARRAY = OptimizationHandlable.optimizer_array
# paramz's gradient transform, kept as the reference for the tree's (check mode and
# sub-objects that are not the root model).
_PARAMZ_TRANSFORM_GRADIENTS = OptimizationHandlable._transform_gradients

# Attributes stored in a root object's ``__dict__``.
_HELD_TREE = "_held_parameter_tree_"
_WRITING_OPTIMIZER_ARRAY = "_writing_optimizer_array_"
# The model's ties, as a tie-name to owner-name map. Kept on the root, so it
# survives the held tree being dropped and rebuilt.
_TIE_ALIASES = "_tie_aliases_"


def _held_root(obj):
    """The root of ``obj``'s paramz hierarchy: the object that holds the tree."""
    root = getattr(obj, "_highest_parent_", None)
    return obj if root is None else root


class ParameterTreeInvalidation:
    """Drops the root's held parameter tree when a mutation may change its structure.

    The held tree depends on constraints, fixes, priors and the parameter layout,
    but not on values. Each method below drops the held tree and then calls paramz.
    Optimiser writes are exempt, as they change values only (see
    :meth:`ParameterTreeMixin.optimizer_array`). Check mode catches a mutation
    that is missed: the held transform then disagrees with paramz's.
    """

    def _drop_held_parameter_tree(self):
        root = _held_root(self)
        if root.__dict__.get(_WRITING_OPTIMIZER_ARRAY):
            return
        root.__dict__.pop(_HELD_TREE, None)


_STRUCTURE_MUTATORS = (
    "trigger_update",
    "constrain",
    "unconstrain",
    "constrain_fixed",
    "unconstrain_fixed",
    "constrain_positive",
    "constrain_negative",
    "constrain_bounded",
    "unconstrain_positive",
    "unconstrain_negative",
    "unconstrain_bounded",
    "fix",
    "unfix",
    "set_prior",
    "unset_priors",
)


# paramz's bare unconstrain does not notify the model, so its cached optimiser
# vector keeps the old transform (see test_cip0017_facade.py). The facade updates
# after these, as ``constrain`` does.
_REFRESH_AFTER = frozenset(
    {"unconstrain", "unconstrain_fixed", "unconstrain_positive", "unconstrain_negative", "unconstrain_bounded"}
)


def _mutator(name):
    def method(self, *args, **kwargs):
        self._drop_held_parameter_tree()
        # Nested mutator calls (paramz's constrain calls unconstrain on itself) do
        # not refresh: the outermost call does.
        depth = self.__dict__.get("_mutator_depth_", 0)
        self.__dict__["_mutator_depth_"] = depth + 1
        try:
            result = getattr(super(ParameterTreeInvalidation, self), name)(*args, **kwargs)
        finally:
            self.__dict__["_mutator_depth_"] = depth
        if depth == 0 and name in _REFRESH_AFTER:
            self.trigger_update()
        return result

    method.__name__ = name
    method.__doc__ = f"Drop the held parameter tree, then call paramz's ``{name}``."
    return method


for _name in _STRUCTURE_MUTATORS:
    setattr(ParameterTreeInvalidation, _name, _mutator(_name))


class ParameterTreeMixin(ParameterTreeInvalidation):
    """Adds the parameter tree to paramz models and parameterized objects.

    Place this first in the bases, so that its ``optimizer_array`` and
    ``_transform_gradients`` take precedence over paramz's.

    The root object holds one tree, built on first use and dropped by any
    structural mutation (see :class:`ParameterTreeInvalidation`). The optimiser's
    gradient transform reads the live ``param_array`` values, so optimiser writes
    do not rebuild the tree.
    """

    @property
    def parameter_tree(self) -> ParameterTree:
        """A fresh snapshot of this object's parameters.

        Not held. Use the optimiser path (``_transform_gradients``) for repeated
        work: it reuses the held tree. The facade benchmark
        (``scripts/parameter_tree_facade_bench.py``) measures the cost of building.
        """
        return ParameterTree.from_model(self, aliases=self.__dict__.get(_TIE_ALIASES))

    def _held_parameter_tree(self) -> ParameterTree:
        """The root's held tree, built from the current structure if it is not held."""
        root = _held_root(self)
        tree = root.__dict__.get(_HELD_TREE)
        if tree is None:
            tree = ParameterTree.from_model(root, aliases=root.__dict__.get(_TIE_ALIASES))
            root.__dict__[_HELD_TREE] = tree
        return tree

    def _has_ties(self) -> bool:
        """True when this object is the root and it has model-level ties."""
        return _held_root(self) is self and bool(self.__dict__.get(_TIE_ALIASES))

    def _qualified(self, name: str) -> str:
        """A parameter name relative to this model, as the tree stores it."""
        return f"{self.hierarchy_name()}.{name}"

    def link_parameter(self, *args, **kwargs):
        self._drop_held_parameter_tree()
        return super().link_parameter(*args, **kwargs)

    def link_parameters(self, *args, **kwargs):
        self._drop_held_parameter_tree()
        return super().link_parameters(*args, **kwargs)

    def unlink_parameter(self, *args, **kwargs):
        param = args[0] if args else kwargs["param"]
        root = _held_root(self)
        tied = set()
        for pair in root.__dict__.get(_TIE_ALIASES, {}).items():
            tied.update(pair)
        prefix = param.hierarchy_name()
        if any(name == prefix or name.startswith(prefix + ".") for name in tied):
            raise ValueError(f"{prefix!r} holds tied parameters; untie them before unlinking")
        self._drop_held_parameter_tree()
        return super().unlink_parameter(*args, **kwargs)

    def _edit_ties(self, edit) -> None:
        """Replace the root's ties with the aliases of ``edit(tree)``, then sync values.

        A member takes its owner's current value, so the next read agrees with
        the tied model. Untying keeps each value as it is.
        """
        if _held_root(self) is not self:
            raise ValueError("ties are set on the model, not on a sub-object")
        new_tree = edit(self._held_parameter_tree())
        values = np.array(self.param_array, copy=True)
        offsets = np.cumsum([0] + [leaf.size for leaf in new_tree.leaves])
        for position, owner in enumerate(new_tree._owner):
            if owner != position:
                values[offsets[position] : offsets[position + 1]] = values[offsets[owner] : offsets[owner + 1]]
        self.__dict__[_TIE_ALIASES] = dict(new_tree.aliases)
        self._drop_held_parameter_tree()
        self.param_array.flat = values
        self.trigger_update()

    def _set_named_fixed(self, name: str, indices, fixed: bool) -> None:
        """Fix or unfix a parameter and every member tied to it, at the same indices."""
        tree = self._held_parameter_tree()
        full = self._qualified(name)
        owner = tree._owner[tree._leaf_position(full)]
        members = [leaf.name for position, leaf in enumerate(tree.leaves) if tree._owner[position] == owner]
        by_name = {param.hierarchy_name(): param for param in self.flattened_parameters}
        for member in members:
            param = by_name[member]
            target = param if indices is None else param[indices]
            if fixed:
                target.fix(warning=False)
            else:
                target.unfix()

    @property
    def optimizer_array(self):
        if self._has_ties():
            return self._held_parameter_tree().flatten(values=self.param_array)
        values = _PARAMZ_OPTIMIZER_ARRAY.fget(self)
        # Skip the check while paramz is still constructing the object.
        if CHECK_PARAMETER_TREE and self.__dict__.get("_param_array_") is not None:
            # At the root, check the held tree (the structure the optimiser uses).
            # A sub-object's optimiser vector is its own, so it gets a fresh snapshot.
            if _held_root(self) is self:
                expected = self._held_parameter_tree().flatten(values=self.param_array)
            else:
                expected = self.parameter_tree.flatten()
            if expected.tobytes() != np.asarray(values).tobytes():
                raise AssertionError(
                    f"parameter tree disagrees with optimizer_array on "
                    f"{self.hierarchy_name()}: {expected!r} != {values!r}"
                )
        return values

    @optimizer_array.setter
    def optimizer_array(self, p):
        # An optimiser write changes values, not structure: flag it so the
        # triggered updates keep the held tree.
        root = _held_root(self)
        previous = root.__dict__.get(_WRITING_OPTIMIZER_ARRAY, False)
        root.__dict__[_WRITING_OPTIMIZER_ARRAY] = True
        try:
            if self._has_ties():
                tree = self._held_parameter_tree()
                values = tree.unflatten(p, values=self.param_array)
                self.param_array.flat = np.concatenate([values[leaf.name].ravel() for leaf in tree.leaves])
                self.trigger_update()
            else:
                _PARAMZ_OPTIMIZER_ARRAY.fset(self, p)
        finally:
            root.__dict__[_WRITING_OPTIMIZER_ARRAY] = previous

    def log_prior(self):
        """The log prior, counting each tied group once when the model has ties."""
        if self._has_ties():
            return self._held_parameter_tree().log_prior(values=self.param_array)
        return super().log_prior()

    def _log_prior_gradients(self):
        """The prior gradient, counting each tied group once when the model has ties."""
        if self._has_ties():
            return self._held_parameter_tree().log_prior_gradient(values=self.param_array)
        return super()._log_prior_gradients()

    def _transform_gradients(self, g):
        """The optimiser's chain rule: from the held tree for the root model.

        Sub-objects keep paramz's method. In check mode the result is compared
        bit-for-bit with paramz's, except for models with ties, which paramz
        does not know about.
        """
        if _held_root(self) is not self:
            return _PARAMZ_TRANSFORM_GRADIENTS(self, g)
        held = self._held_parameter_tree().transform_gradients(g, values=self.param_array)
        if CHECK_PARAMETER_TREE and not self._has_ties():
            expected = _PARAMZ_TRANSFORM_GRADIENTS(self, np.array(g, dtype=np.float64, copy=True))
            if np.asarray(expected).tobytes() != held.tobytes():
                raise AssertionError(
                    f"held parameter tree disagrees with paramz's gradient transform on "
                    f"{self.hierarchy_name()}: {expected!r} != {held!r}"
                )
        return held
