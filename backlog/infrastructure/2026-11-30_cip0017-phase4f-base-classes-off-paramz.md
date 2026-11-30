---
id: 2026-11-30_cip0017-phase4f-base-classes-off-paramz
title: "CIP-0017 Phase 4f: Parameterized, Param and ObsAr stop inheriting from paramz"
status: Completed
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

- [x] `Parameterized`, `Param` and `ObsAr` do not inherit from any paramz class
- [x] No `paramz` import in `parameterized.py`, `param.py`, `priorizable.py`, `variational.py` or `observable_array.py`
- [x] Transformations are owned by GPy with the same names and behaviour. Pickles written before this change still load (the class path is `_paramz.transformations`); pickles written after it record `GPy.core.parameterization.transformations`, which also loads on `release/1.16`:
  - [x] implementations live in `GPy/core/parameterization/transformations.py`, with `f`, `finv`, `gradfactor`, `log_jacobian`, `log_jacobian_grad`, `initialize`, `domain` and the `__fixed__` sentinel (`FIXED`, `UNFIXED`)
  - [x] `GPy/core/parameterization/_paramz/transformations.py` re-exports the GPy classes, so `_paramz.transformations.Logexp is transformations.Logexp`
  - [x] a pickle of a model with `Logexp`/`Logistic` (stored as `GPy.core.parameterization._paramz.transformations.<Name>`) loads in 1.20 as the same class (covered by `test_cip0017_phase4f_transformations.py`; not a whole-model fixture)
  - [x] `Logistic`'s instance cache keeps working (the `Logistic(lower, upper)` constructor and `Logistic.__new__` behaviour are unchanged)
  - [x] the optimiser path and the tree's `transform_gradients`/`log_jacobian` use the GPy classes; the GPy-internal `Logexp`/`Logistic` uses in likelihoods, models and `variational.py` are unchanged
- [x] Full suite green; 1.16 and 1.20 pickle fixtures still load (1186 passed, 11 skipped)
- [x] Speed bar re-checked: one objective-plus-gradient call within 2% of paramz on the 30-point GP (+0.82%, 0.3178 ms vs 0.3152 ms) and the 200-point sparse model (+0.24%, 1.0874 ms vs 1.0848 ms) (CIP-0017 Phase 4 decision 4)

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

Transformations are in scope here, not deferred. They are part of the optimiser and
parameter contract, so GPy must own them (CIP-0017, Transformations decision,
2026-11-30). Pickles store them under the `_paramz.transformations` path, so that
path must keep resolving until 5b.

### 2026-11-30 (worktree `GPy-cip0017-phase4f`, branch `cip0017-phase4f-base-classes`)

Transformations moved first. The base classes are not done:

- `GPy/core/parameterization/transformations.py` now holds the implementation (copied from the vendor, domains from `GPy.core.parameterization.domains`). `_paramz/transformations.py` re-exports it.
- `priorizable.py`, `variational.py` and `parameter_tree.py` import from the GPy module.
- `PARAMZ_INVENTORY.txt` regenerated: four paramz import sites removed.
- New tests: `GPy/testing/test_cip0017_phase4f_transformations.py` (identity across the three paths, legacy and new pickles, Logistic round trip).

Still open after 4f-1 (split into bottom-up sub-steps):

- **4f-1 (done):** Transformations (`transformations.py`).
- **4f-2 (done):** `lists_and_dicts`, `observable`, `pickleable`, and `observable_array` (`ObsAr`) moved into `GPy/core/parameterization/`, with `_paramz/core/` re-exports. `ObsAr` no longer inherits from any paramz class; `observable_array.py` has no paramz imports; `test_cip0017_phase4f_obsar.py` covers MRO, identity across paths, legacy pickles, and observer notifications.
- **4f-3 (done):** Core mixin stack (`parentable`, `updateable`, `gradcheckable`, `nameable`, `index_operations`, `indexable`, `constrainable`, `parameter_core`, plus `HierarchyError`) moved into `GPy/core/parameterization/`, with `_paramz/core/` re-exports. `Priorizable` has no `_paramz` classes in its MRO and no `paramz` imports; `parameter_tree.py` imports `OptimizationHandlable` from GPy.
- **4f-4 (done):** `Param`, `Parameterized` (+ `ParametersChangedMeta`), and `Model` moved off paramz; `_paramz/{param,parameterized}.py` re-export the GPy classes. Zero `paramz` imports in `parameterized.py`, `param.py`, `priorizable.py`, `variational.py`, `observable_array.py`, `parameter_tree.py`, `transformations.py`, and `model.py`. `test_cip0017_phase4f_base_classes.py` verifies clean MROs, zero paramz imports, alias identity, legacy `Param` pickles, and `GPY_CHECK_PARAMETER_TREE=1` parity. Full suite green (1186 passed, 11 skipped); speed bar passed (+0.82% on 30-point GP, +0.24% on 200-point sparse GP).

