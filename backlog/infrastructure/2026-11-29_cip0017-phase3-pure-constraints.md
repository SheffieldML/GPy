---
id: 2026-11-29_cip0017-phase3-pure-constraints
title: "CIP-0017 Phase 3 constraints and priors as pure functions"
status: Ready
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

- [ ] A test for each constraint type
- [ ] Backlog bug `set-prior-overwrites-transform` closed by this change

## Implementation Notes

The `set_prior` bug is `backlog/bugs/2026-11-29_set-prior-overwrites-transform.md`.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 was accepted.
