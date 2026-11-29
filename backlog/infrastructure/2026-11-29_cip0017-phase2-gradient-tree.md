---
id: 2026-11-29_cip0017-phase2-gradient-tree
title: "CIP-0017 Phase 2 gradient combination on the parameter tree"
status: Ready
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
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

- [ ] Gradients equal the paramz-era gradients within 1e-10 on the regression corpus
- [ ] No per-parameter index arithmetic remains in the gradient path

## Implementation Notes

Round-off from summation order is the only expected difference.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 was accepted.
