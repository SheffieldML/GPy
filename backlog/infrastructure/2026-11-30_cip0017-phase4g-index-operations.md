---
id: 2026-11-30_cip0017-phase4g-index-operations
title: "CIP-0017 Phase 4g: index operations off paramz for GP, HeteroscedasticGaussian and SSGPLVM"
status: Completed
priority: Medium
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

# Task: CIP-0017 Phase 4g: index operations off paramz

## Description

`_parent_index_` and `_raveled_index` are paramz internals. They are used by
`GPy.core.GP`, `GPy.likelihoods.Gaussian` (`HeteroscedasticGaussian`) and
`GPy.models.SSGPLVM`. The API inventory excludes underscore names, so these are
not public, but the public classes depend on them. Phase 0 recorded this as open
question 5.

Replace these uses with the tree's own index (the tree already knows each leaf's
position in the flat vector). Keep the public subset of the facade unchanged.

## Acceptance Criteria

- [x] `GP`, `HeteroscedasticGaussian` and `SSGPLVM` no longer reference `_parent_index_` or `_raveled_index`
- [x] `scripts/api_inventory.py --check` stays green
- [x] Heteroscedastic and SSGPLVM test suites pass unchanged (plus `test_cip0017_phase4g_index_operations.py`)
- [x] `PARAMZ_INVENTORY.txt` regenerated and the counts reviewed (GPy-code uses of `_parent_index_` dropped from 11 to 0)

## Implementation Notes

- Open question 5 in CIP-0017 needs a recorded answer for the underscore names,
  which the inventory cannot decide.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md) (Phase 4 status, 2026-11-30)

## Progress Updates

### 2026-11-30

Created when Phase 4 was reopened.

Completed on branch `cip0017-phase4f-base-classes`:
- Replaced `self.X._parent_index_` in `GPy/core/gp.py`, `self.variance._parent_index_` in `GPy/likelihoods/gaussian.py` (`HeteroscedasticGaussian.resize_for_data`), and `dc[...]._parent_index_` in `GPy/models/ss_gplvm.py` (`IBPPosterior.__getitem__` and `SLVMPosterior.__getitem__`) with `self.parameters.index(...)` (identity-based `ArrayList.index`).
- Restored `__getitem__` and `__setitem__` directly on `Parameterized` so `scripts/api_inventory.py --check` passes with zero diff.
- Regenerated `PARAMZ_INVENTORY.txt`: `_parent_index_` uses outside the parameterization layer dropped from 11 to 0.
- Added `GPy/testing/test_cip0017_phase4g_index_operations.py`; 286 passed, 3 skipped across CIP-0017 + `test_model.py`.
