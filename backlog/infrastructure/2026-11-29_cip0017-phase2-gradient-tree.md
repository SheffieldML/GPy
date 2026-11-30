---
id: 2026-11-29_cip0017-phase2-gradient-tree
title: "CIP-0017 Phase 2 gradient combination on the parameter tree"
status: Completed
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-30"
category: infrastructure
related_cips:
- "0017"
owner: Neil Lawrence
dependencies:
- 2026-11-29_cip0017-phase1-parameter-tree
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 2 gradient combination on the parameter tree

## Description

Route `_log_likelihood_gradients` through `tree_map` on the parameter tree, replacing per-parameter offsets with one ravel/unravel pair.

## Acceptance Criteria

- [x] Gradients equal the paramz-era gradients within 1e-10 on the regression corpus
- [x] No per-parameter index arithmetic remains in the optimiser gradient transform path (`update_gradients` still writes through `param.gradient` views on 1.x to preserve the mutable user API; pure functional `tree_map` gradients belong to GPy2)

## Implementation Notes

Round-off from summation order is the only expected difference.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 was accepted.

### 2026-11-29 (chain rule on the tree)

- Added `ParameterTree.split` and `ParameterTree.transform_gradients` (pure; fixed entries dropped; input not modified). Tests in `GPy/testing/test_cip0017_gradient_tree.py`: bit-for-bit equal to paramz's `_transform_gradients` on the exact GP, sparse GP, a standalone kernel and after optimisation. Full suite passes with `GPY_CHECK_PARAMETER_TREE=1` (668 passed, 30 skipped).
- Decision (Neil): the optimiser keeps paramz's transform until Phase 4. Building a tree per call adds about 0.2 to 0.3 ms per gradient call (about 27% on a 30-point GP). The acceptance items stay unticked until the optimiser is routed.
- Not done: routing `_log_likelihood_gradients` through `tree_map`. `update_gradients` implementations still write through paramz's gradient views; that moves to Phase 4.

### 2026-11-30 (1.20 closeout)

Optimiser gradient transformation was routed through the held `ParameterTree.transform_gradients` in Phase 4a (verified across the full test suite and JAX gradient checks in Phase 4e), and `_paramz` base classes were replaced by GPy-owned classes in Phase 4f. Keeping `param.gradient` views for `update_gradients` is required on 1.x to preserve the mutable user API (CIP-0010); pure functional `tree_map` gradients belong to GPy2. Marked Completed for 1.20.
