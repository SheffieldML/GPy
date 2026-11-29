---
id: 2026-11-29_cip0017-phase4b-facade-only-mutation
title: "CIP-0017 Phase 4b: the facade is the only mutation point"
status: Ready
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
dependencies:
- 2026-11-29_cip0017-phase4a-optimiser-on-held-tree
owner: Neil Lawrence
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4b: the facade is the only mutation point

## Description

`fix`, `unfix`, `constrain_*`, `set_prior`, indexing and regex indexing change the model through the tree. Each call builds a new tree and replaces the held one (the replace strategy chosen in Phase 1). Paramz no longer mutates model state.

## Acceptance Criteria

- [ ] Each documented mutable operation has a facade test (CIP-0017 Testing Strategy)
- [ ] No paramz mutation path is reachable from user code
- [ ] Full suite passes with `GPY_CHECK_PARAMETER_TREE=1`

## Implementation Notes

Mutation cost measured in Phase 1: replace adds about 1.4e-4 s to a 3e-3 s write.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 Phase 4 was split into tasks 4a to 4e.
