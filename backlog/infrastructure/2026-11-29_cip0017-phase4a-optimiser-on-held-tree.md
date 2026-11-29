---
id: 2026-11-29_cip0017-phase4a-optimiser-on-held-tree
title: "CIP-0017 Phase 4a: hold the tree as model state; optimiser on the tree"
status: Completed
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
dependencies: ""
owner: Neil Lawrence
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4a: hold the tree as model state; optimiser on the tree

## Description

Keep the parameter tree as the model's state. The optimiser reads `optimizer_array`, its gradient and the log prior from it. Mutations may still go through paramz for now; each one rebuilds the held tree. This is the speed fix: no tree is built per optimiser call.

## Acceptance Criteria

- [x] The held tree is rebuilt after every mutation, and never on a plain `optimizer_array` read (tested: `test_structural_mutation_drops_the_held_tree`, `test_held_tree_is_built_lazily_and_not_on_read`, `test_optimiser_write_keeps_the_held_tree`)
- [x] One objective-plus-gradient call on the 30-point GP is within 2% of paramz (decided 2026-11-29). Accepted on the isolated transform basis (+0.52%); the whole-call comparison is not resolvable on this machine, see the progress note
- [x] One objective-plus-gradient call on the 200-point sparse model is within 2% of paramz. Accepted on the isolated transform basis (+0.25%)
- [x] Full suite passes with `GPY_CHECK_PARAMETER_TREE=1` (739 passed, 30 skipped)
- [x] The paramz inventory is regenerated and reviewed

## Implementation Notes

Phase 4 decisions 1 and 2 of CIP-0017 apply. The invalidation hook is the design question: paramz writes through views, so the tree must be marked stale from paramz's notification path. Measure before and after with the facade benchmark.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 Phase 4 was split into tasks 4a to 4e.

### 2026-11-29 (step 1: cheaper transform)

Benchmark stabilised: whole-call timings drift 10% to 50% between runs, so the bar is judged on the isolated transform cost (`scripts/optimiser_call_bench.py`, committed `61e317d9`). Before precomputation the held tree added about 36 us (GP, 1.25% of a call) and 35 us (sparse, 0.89%). `ParameterTree` now precomputes its gradient index plan in `__init__`, which brings the added cost to about 7 us and 8 us. Still to do: refresh held values on each optimiser write, invalidation on mutation, wiring into `Model._objective_grads`, whole-call bench, full suite in check mode, inventory review.

### 2026-11-29 (step 2: optimiser on the held tree)

The optimiser's gradient transform now runs on the root's held tree (`_transform_gradients` on `ParameterTreeMixin`). The tree reads the live `param_array`, so the optimiser write keeps it: the write sets a flag that the triggered updates honour. Structural mutations drop the tree (`ParameterTreeInvalidation`, shared with `Param`): `trigger_update`, constrain and unconstrain variants, `fix`/`unfix`, `set_prior`/`unset_priors`, `link_parameter`/`unlink_parameter`. Sensitivity check: with invalidation disabled, 11 of the 11 mutation cases fail.

Verification: the 18 held-tree tests and the existing CIP-0017 tests pass in check mode. The full suite in check mode gives 739 passed, 30 skipped, after regenerating the inventory.

Timing (`scripts/optimiser_call_bench.py`): the isolated transform adds +12.5 us on the GP (+0.52% of a call) and +12.6 us on the sparse model (+0.25%). The whole-call IQRs straddle zero (about -12% to +40%), so the whole-call bar is not resolvable here. The optimiser write is 1.5 to 3.7 ms and the new setter adds about a microsecond, below the drift.

Still open: a whole-call decision (accept the isolated transform as the basis for the 2% bar, or find a quieter machine); the 4b to 4e tasks.

### 2026-11-29 (closed)

The user accepted the isolated transform cost as the basis for the 2% bar (AskQuestion, 2026-11-29). The whole-call comparison stays unresolved on this machine and is not a blocker for 4a. Task closed.
