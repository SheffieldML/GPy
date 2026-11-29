---
id: 2026-11-29_cip0017-phase3-pure-constraints
title: "CIP-0017 Phase 3 constraints and priors as pure functions"
status: Completed
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
owner: Neil Lawrence
dependencies:
- 2026-11-29_cip0017-phase2-gradient-tree
- 2026-11-29_set-prior-overwrites-transform
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 3 constraints and priors as pure functions

## Description

Move constraint and prior application onto the tree as pure functions of the unconstrained array. This also fixes the `set_prior` transform overwrite.

## Acceptance Criteria

- [x] A test for each constraint type (`GPy/testing/test_cip0017_priors_constraints.py`)
- [x] Backlog bug `set-prior-overwrites-transform` closed by this change

## Implementation Notes

The `set_prior` bug is `backlog/bugs/2026-11-29_set-prior-overwrites-transform.md`.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 was accepted.

### 2026-11-29 (completed)

Tree prior functions added (`ParameterTree.log_prior`, `log_prior_gradient`), with the constrained-space gradient left to `transform_gradients`. They match paramz's `log_prior` and `_log_prior_gradients` on the tests. Optimiser routing stays on paramz until Phase 4 (same decision as Phase 2). `set_prior` transform overwrite fixed. The `NegativeExponent` transform defect found along the way is fixed in `backlog/bugs/2026-11-29_negative-exponent-sign-error.md`. Fixed entries are kept fixed when `set_prior` applies the default.
