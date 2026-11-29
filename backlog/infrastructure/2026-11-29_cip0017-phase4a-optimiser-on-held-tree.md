---
id: 2026-11-29_cip0017-phase4a-optimiser-on-held-tree
title: "CIP-0017 Phase 4a: hold the tree as model state; optimiser on the tree"
status: In Progress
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

- [ ] The held tree is rebuilt after every mutation, and never on a plain `optimizer_array` read
- [ ] One objective-plus-gradient call on the 30-point GP is within 2% of paramz (decided 2026-11-29)
- [ ] One objective-plus-gradient call on the 200-point sparse model is within 2% of paramz
- [ ] Full suite passes with `GPY_CHECK_PARAMETER_TREE=1`
- [ ] The paramz inventory is regenerated and reviewed

## Implementation Notes

Phase 4 decisions 1 and 2 of CIP-0017 apply. The invalidation hook is the design question: paramz writes through views, so the tree must be marked stale from paramz's notification path. Measure before and after with the facade benchmark.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 Phase 4 was split into tasks 4a to 4e.

### 2026-11-29 (step 1: cheaper transform)

Benchmark stabilised: whole-call timings drift 10% to 50% between runs, so the bar is judged on the isolated transform cost (`scripts/optimiser_call_bench.py`, committed `61e317d9`). Before precomputation the held tree added about 36 us (GP, 1.25% of a call) and 35 us (sparse, 0.89%). `ParameterTree` now precomputes its gradient index plan in `__init__`, which brings the added cost to about 7 us and 8 us. Still to do: refresh held values on each optimiser write, invalidation on mutation, wiring into `Model._objective_grads`, whole-call bench, full suite in check mode, inventory review.
