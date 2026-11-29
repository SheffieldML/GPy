---
id: 2026-11-29_cip0017-phase4b-facade-only-mutation
title: "CIP-0017 Phase 4b: the facade is the only mutation point"
status: Completed
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
dependencies:
- 2026-11-29_cip0017-phase4a-optimiser-on-held-tree
spawned_tasks:
- 2026-11-29_cip0017-phase4b2-indexed-mutation
owner: Neil Lawrence
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4b: the facade is the only mutation point

## Description

`fix`, `unfix`, `constrain_*`, `unconstrain*`, `set_prior` and `unset_priors` change the model through the tree: each one drops the held tree, runs paramz's mutation, and refreshes the model so paramz's cached optimiser vector matches. Indexed writes and regex indexing are not in this slice; they move to `2026-11-29_cip0017-phase4b2-indexed-mutation`.

The public GPy methods stay paramz-backed. Making paramz's mutators private would break the documented API (`API_INVENTORY.txt`) for 185 library call sites and every user. The decision on 2026-11-29 was to reword the criterion instead: the held tree is the only source of the optimiser vector and transform, and the facade refreshes it after each mutation.

## Acceptance Criteria

- [x] Facade tests for each documented constraint, fix and prior mutation (`GPy/testing/test_cip0017_facade.py`, 15 cases)
- [x] The held tree is the only source of the optimiser vector and transform; each mutation drops the held tree, and the unconstrain family refreshes the model (paramz's bare unconstrain left a stale cached optimiser vector before this task)
- [x] Full suite passes with `GPY_CHECK_PARAMETER_TREE=1` (737 passed, 30 skipped; `test_inla_hyperparameters.py` 18 passed)
- [ ] Indexed writes and regex indexing have facade tests (deferred to 4b2)

## Implementation Notes

Mutation cost measured in Phase 1: replace adds about 1.4e-4 s to a 3e-3 s write.

The refresh after the unconstrain family runs only for the outermost call (a depth counter on the object), so paramz's `constrain`, which calls `unconstrain` on itself, triggers one update, as before.

Privatising paramz's mutators (the original reading of the criterion) would need either a rename with wrappers, which leaves the paramz path reachable through `super()` and is mostly churn, or a GPy-owned constraint store, which is a rewrite of paramz's constraint layer and would need its own CIP. Neither is in CIP-0017 Phase 4.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)
- Commit: `b47e305b` (refresh after unconstrain; facade tests)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 Phase 4 was split into tasks 4a to 4e.

### 2026-11-29 (closure)

Facade slice done: constraints, fixes and priors tested against the held tree in check mode. Found and fixed a paramz staleness bug: after a bare `unconstrain*`, paramz's cached `optimizer_array` kept the removed transform. The user chose to keep the public API and reword the privacy criterion. Indexed writes and regex indexing are deferred to 4b2.
