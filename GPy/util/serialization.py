# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
"""Safe helpers for JSON ``to_dict`` / ``from_dict`` serialization (CIP-001E)."""

from __future__ import annotations


def resolve_gpy_class(class_path, expected_base):
    """Resolve a serialized ``GPy.*`` class name without ``eval``.

    Only dotted names whose every component is a Python identifier and whose
    first component is exactly ``GPy`` are accepted. The name is resolved with
    successive ``getattr`` from the ``GPy`` package. The result must be a
    class that is a subclass of ``expected_base``.

    :param class_path: Value of the dict ``\"class\"`` field from a saved model.
    :param expected_base: Base class the resolved type must subclass.
    :returns: The resolved class object.
    :raises ValueError: If ``class_path`` is not a safe ``GPy.*`` class path
        or does not subclass ``expected_base``.
    """
    if not isinstance(class_path, str):
        raise ValueError(
            f"Serialized class must be a string, got {type(class_path).__name__}"
        )
    parts = class_path.split(".")
    if len(parts) < 2 or parts[0] != "GPy":
        raise ValueError(
            f"Serialized class must be a dotted name under GPy.*, got {class_path!r}"
        )
    if not all(part.isidentifier() for part in parts):
        raise ValueError(
            f"Serialized class must be a dotted identifier path under GPy.*, "
            f"got {class_path!r}"
        )

    import GPy

    obj = GPy
    for part in parts[1:]:
        try:
            obj = getattr(obj, part)
        except AttributeError as exc:
            raise ValueError(
                f"Unknown serialized GPy class {class_path!r}"
            ) from exc

    if not isinstance(obj, type):
        raise ValueError(
            f"Serialized class path {class_path!r} did not resolve to a class"
        )
    if not issubclass(obj, expected_base):
        raise ValueError(
            f"Serialized class {class_path!r} is not a subclass of "
            f"{expected_base.__module__}.{expected_base.__qualname__}"
        )
    return obj
