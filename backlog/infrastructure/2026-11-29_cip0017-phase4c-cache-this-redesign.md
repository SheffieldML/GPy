---
id: 2026-11-29_cip0017-phase4c-cache-this-redesign
title: "CIP-0017 Phase 4c: redesign Cache_this off paramz"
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

# Task: CIP-0017 Phase 4c: redesign Cache_this off paramz

## Description

`Cache_this` has 114 paramz-backed uses, mostly as a kernel decorator. Its redesign is part of switching the model layer off paramz (CIP-0017 Phase 4 decision 3). It must not depend on the paramz observer machinery.

## Acceptance Criteria

- [ ] `Cache_this` no longer imports paramz
- [ ] Kernel decorator uses keep their behaviour (full suite)
- [ ] Cache invalidation is tested after a parameter change

## Implementation Notes

Phase 0 results list the 114 uses. Phase 4 decision 3.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 Phase 4 was split into tasks 4a to 4e.
