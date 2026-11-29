---
id: 2026-11-29_cip0017-phase4b2-indexed-mutation
title: "CIP-0017 Phase 4b2: indexed writes and regex indexing through the facade"
status: Completed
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

Indexed writes (`param[indices] = values`, `param[mask] = ...`) and regex indexing (`m['.*variance'] = ...`) change `param_array` through paramz's `__setitem__`. They change values, not structure, so the held tree does not need to be dropped. The optimiser vector comes from the live `param_array`, not from the tree's stored snapshot.

## Acceptance Criteria

- [x] Indexed writes keep the optimiser vector in step with `param_array`. Checked by probe: after an index write, the optimiser vector matches paramz's, and the held tree is kept
- [x] Regex indexing writes match paramz's results (`m['.*variance'] = 3.0` sets each match, and the optimiser vector follows)
- [x] Facade tests for indexed, slice, mask and regex writes, including an optimiser-space gradient check against finite differences (`GPy/testing/test_cip0017_facade.py`)
- [x] Full suite passes with `GPY_CHECK_PARAMETER_TREE=1`

## Implementation Notes

The premise in the first draft was wrong: indexed writes do not need to drop the held tree, because the tree reads the live values. The real gap was that `ParameterTree.flatten()` read the tree's stored snapshot, so `held.flatten()` went stale after an indexed write. The optimiser path was not affected, because it passes `values=param_array` to `transform_gradients`. The fix adds `values=` to `unconstrained` and `flatten`, and the check mode now compares the held tree at the root, which previously it did not (it compared a fresh snapshot).

Check mode builds the held tree on read at the root. This is the point of the check, so the lazy-build test is skipped in check mode.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)
- Spawned from: `2026-11-29_cip0017-phase4b-facade-only-mutation`

## Progress Updates

### 2026-11-29

Created when 4b closed on the mutations slice (constraints, fixes, priors).

### 2026-11-29 (closure)

Probed indexed and regex writes in check mode: the optimiser vector stays correct and the held tree is kept. Found that `held.flatten()` read a stale snapshot after a write; added `values=` to `flatten` and `unconstrained`, and made the root check use the held tree. Facade tests added for indexed writes.
