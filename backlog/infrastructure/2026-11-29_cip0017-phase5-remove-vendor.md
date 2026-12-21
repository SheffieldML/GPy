---
id: 2026-11-29_cip0017-phase5-remove-vendor
title: "CIP-0017 Phase 5b (GPy2): remove the vendored paramz and aliases"
status: Proposed
priority: Low
created: "2026-11-29"
last_updated: "2026-11-30"
category: infrastructure
related_cips:
- "0017"
- "0010"
owner: Neil Lawrence
dependencies:
- 2026-11-30_cip0017-phase4f-base-classes-off-paramz
- 2026-11-30_cip0017-phase5a-deprecate-paramz-names
blocked_by: "GPy2 release decision (CIP-0010)"
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 5b (GPy2): remove the vendored paramz and aliases

## Description

Delete `_paramz`, its bootstrap script and the observer code, and remove the
deprecated names from Phase 5a. This happens in the GPy2 line. CIP-0010 says
nothing user-facing is removed during 1.x, so this task does not run on 1.20.

The earlier version of this task ran Phase 5 on 1.20. That was revised on
2026-11-30 after checking CIP-0010 and the Phase 4 status.

## Acceptance Criteria

- [ ] No `paramz` string in the GPy2 package
- [ ] `API_INVENTORY.txt` changes reviewed and justified
- [ ] Pickles from 1.16 and 1.20 still load through the compatibility unpickler
- [ ] GPy2 release decision recorded

## Implementation Notes

Caching: `Cache_this` invalidation for `ObsAr` and `Param` inputs must not depend on
observer hooks when they are removed. `GPy/testing/test_cip0017_caching.py` must
keep passing.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md) (Phase 5b)
- CIP: [CIP-0010](../../cip/cip0010.md) (GPy2 contract)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 was accepted.

### 2026-11-30

Revised to Phase 5b and set Deferred. Removal waits for GPy2, and 5a adds the
warnings on 1.20.

### 2026-12-21

Status changed from Deferred to Proposed: the backlog validator has no Deferred
status. The task is still blocked (`blocked_by`) on the GPy2 release decision and
is out of scope for 1.20 (CIP-001F).
