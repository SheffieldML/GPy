---
id: 2026-11-29_cip0017-phase4-model-layer
title: "CIP-0017 Phase 4 switch the model layer off paramz"
status: Completed
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-30"
category: infrastructure
related_cips:
- "0017"
owner: Neil Lawrence
dependencies:
- 2026-11-29_cip0017-phase3b-ties
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4 switch the model layer off paramz

## Description

`Parameterized` stops using paramz. The facade is the only mutation point. Before observers are removed, decide what replaces `VerboseOptimization`'s use of `add_observer` (reached from `optimize(messages=True)`), the `parameters_changed` extension hook, and the scope of `Cache_this`. These are open decisions recorded in CIP-0017 Phase 0 results.

## Acceptance Criteria

- [x] Full suite green (check mode, 830 tests, 2026-11-29; see the 4e progress note)
- [x] JAX `grad` of the log likelihood with respect to the tree matches hand gradients for the exact and sparse models (gated on JAX; 4e)
- [x] Decisions on `messages=True`, `parameters_changed` and `Cache_this` recorded in the CIP

## Implementation Notes

The three decisions are recorded in CIP-0017 Phase 4 decisions: callback for `messages=True`, `parameters_changed` kept as the hook, `Cache_this` in scope.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 was accepted. Blocked on decisions recorded in Phase 0 results.

### 2026-11-29 (later)

Decisions recorded in CIP-0017; task is no longer blocked.

### 2026-11-29 (split)

Split into tasks 4a to 4e, done in order, with a speed bar of within 2% of paramz (CIP-0017 Phase 4 decisions 4 and 5). This umbrella task stays open until all five are complete.

### 2026-11-29 (4e)

4a to 4e are complete. The two acceptance criteria above are ticked. The task stays Ready: `Parameterized` still inherits from paramz (the vendored base is removed in Phase 5), so the title's "switch off paramz" is not yet met.

### 2026-11-30

Phase 4 reopened. The umbrella acceptance now requires 4f (base classes and transformations), 4g (index operations) and 4h (save, load and HDF5) to be complete. The earlier note that the vendored base is removed in Phase 5 is superseded: Phase 5a (1.20) only adds warnings, and Phase 5b (GPy2) removes the vendor. See CIP-0017 Phase 4 status.

### 2026-11-30 (complete)

Subtasks 4f, 4g and 4h are complete and merged into `main` (`a378b15d`). All GPy base classes (`Parameterized`, `Param`, `ObsAr`, `Priorizable`, `Model`, transformations) are owned by GPy with zero `_paramz` classes in their MROs, all `_parent_index_` uses are removed from GPy code, and `GPy.load` uses a GPy-owned compatibility unpickler. Marked Completed.
