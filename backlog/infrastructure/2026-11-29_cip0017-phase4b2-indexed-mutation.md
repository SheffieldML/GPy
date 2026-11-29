---
id: 2026-11-29_cip0017-phase4b2-indexed-mutation
title: "CIP-0017 Phase 4b2: indexed writes and regex indexing through the facade"
status: Ready
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
dependencies:
- 2026-11-29_cip0017-phase4b-facade-only-mutation
owner: Neil Lawrence
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4b2: indexed writes and regex indexing through the facade

## Description

Indexed writes (`param[indices] = values`, `param[mask] = ...`) and regex indexing (`m['.*variance']`) still go through paramz's `__setitem__` and `__getitem__` on `Param`. They change `param_array` without a facade mutation, so the held tree is not dropped on this path unless the write triggers an update. Route them through the facade and test them, following Phase 4b.

## Acceptance Criteria

- [ ] Indexed writes on `Param` drop the held tree and keep the optimiser vector in step with `param_array`
- [ ] Regex indexing reads and writes match paramz's results
- [ ] Facade tests for indexed writes and regex indexing (`GPy/testing/test_cip0017_facade.py`)
- [ ] Full suite passes with `GPY_CHECK_PARAMETER_TREE=1`

## Implementation Notes

Indexed writes change values, not structure, so the held tree may stay in place; the optimiser vector depends on `param_array`, which the held tree reads live. Check whether paramz's `__setitem__` calls `trigger_update`, and whether `optimizer_array` is stale after an indexed write, before deciding what to drop.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)
- Spawned from: `2026-11-29_cip0017-phase4b-facade-only-mutation`

## Progress Updates

### 2026-11-29

Created when 4b closed on the mutations slice (constraints, fixes, priors).
