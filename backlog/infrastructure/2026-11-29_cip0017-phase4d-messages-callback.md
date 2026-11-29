---
id: 2026-11-29_cip0017-phase4d-messages-callback
title: "CIP-0017 Phase 4d: progress callback instead of observers for messages"
status: Completed
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
dependencies:
- 2026-11-29_cip0017-phase4c-cache-this-redesign
owner: Neil Lawrence
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4d: progress callback instead of observers for messages

## Description

`optimize(messages=True)` passed a paramz observer into `VerboseOptimization`, which printed from inside the `optimizer_array` setter. It now wraps the optimiser-facing evaluations (`_objective_grads`, `_objective`, `_grads`) and reports after each one returns. `parameters_changed` stays as the documented override hook (CIP-0017 Phase 4 decision 2).

## Acceptance Criteria

- [x] `optimize(messages=True)` runs and prints the same columns for the existing tests (`test_cip000F_facade_coverage.py`). The printed numbers change by one row (see below)
- [x] `VerboseOptimization` makes no `add_observer` calls (`test_verbose_optimization_does_not_register_an_observer`). GPy's own code still calls `add_observer` in `Cache_this` (`caching.py`). Those observers are tracked in Phase 5, as in 4c. The original wording ("GPy's own code makes no `add_observer` calls") was reworded on 2026-11-29 after that finding
- [x] Subclasses overriding `parameters_changed` still run during a `messages=True` optimise (`test_subclass_parameters_changed_still_runs_during_messages_optimise`)

## Implementation Notes

Phase 4 decisions 1 and 2. The verbose observer ran inside paramz's `optimizer_array` setter, before the new point was evaluated. Its row therefore showed the previous evaluation's objective and gradient. A probe on `GPRegression` with L-BFGS-B confirmed this, and paramz's observer ordering explains it (the verbose print has priority 0, and `parameters_changed` has priority -100, so the print runs first).

The report now runs after each evaluation, so each row describes the point just evaluated. The first row shows a real gradient norm, where before it showed `nan`. This is a user-visible change to the verbose output, chosen on 2026-11-29.

`messages=False` wraps nothing, so the non-verbose path costs nothing extra.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)
- Tests: `GPy/testing/test_cip0017_messages.py`

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 Phase 4 was split into tasks 4a to 4e.

### 2026-11-29 (closure)

Replaced the observer with `VerboseOptimization.reporting`. Removed the `remove_observer` call in `__exit__`. Regenerated `PARAMZ_INVENTORY.txt` (the two verbose observer uses are gone). The sensitivity check fails the observer test against HEAD. The full suite passes in check mode.
