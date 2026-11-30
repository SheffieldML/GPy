---
id: 2026-11-30_cip0017-phase4f-base-classes-off-paramz
title: "CIP-0017 Phase 4f: Parameterized, Param and ObsAr stop inheriting from paramz"
status: Ready
priority: High
created: "2026-11-30"
last_updated: "2026-11-30"
category: infrastructure
related_cips:
- "0017"
owner: Neil Lawrence
dependencies:
- 2026-11-29_cip0017-phase4e-model-ties-and-jax-check
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4f: base classes and transformations off paramz

## Description

Phase 4 subtasks 4a to 4e left the tree running beside paramz. The public classes
still inherit from it:

- `GPy/core/parameterization/parameterized.py`: `Parameterized(ParameterTreeMixin, paramz.Parameterized, Priorizable)`
- `GPy/core/parameterization/param.py`: `Param(ParameterTreeInvalidation, paramz.Param, Priorizable)`
- `GPy/core/parameterization/observable_array.py`: `ObsAr` is `paramz.core.observable_array.ObsAr`
- `GPy/core/parameterization/transformations.py` re-exports paramz transformations (public names)
- `Priorizable` and `variational.py` import paramz directly

This task removes those base classes and imports from the model layer. The
classes keep their public behaviour. The vendored package is not deleted here
(that is Phase 5b).

## Acceptance Criteria

- [ ] `Parameterized`, `Param` and `ObsAr` do not inherit from any paramz class
- [ ] No `paramz` import in `parameterized.py`, `param.py`, `priorizable.py`, `variational.py` or `observable_array.py`
- [ ] Transformations are owned by GPy with the same names, behaviour and pickled form
- [ ] Full suite green; 1.16 and 1.20 pickle fixtures still load
- [ ] Speed bar re-checked: one objective-plus-gradient call within 2% of paramz on the 30-point GP and the 200-point sparse model (CIP-0017 Phase 4 decision 4)

## Implementation Notes

- `ObsAr` notifies observers today; `Cache_this` invalidation (Phase 4c) relies on
  that. Replace the notification with the version bump that 4c already uses for
  in-place mutators, and check `GPy/testing/test_cip0017_caching.py`.
- Keep `GPY_CHECK_PARAMETER_TREE=1` parity passing while the bases change.
- Index operations (`_parent_index_`, `_raveled_index`) are task 4g.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md) (Phase 4 status, 2026-11-30)

## Progress Updates

### 2026-11-30

Created when Phase 4 was reopened. The 4a to 4e subtasks were complete, but the
base classes still inherit from paramz.
