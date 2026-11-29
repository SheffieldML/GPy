---
id: 2026-11-29_cip0017-phase4c-cache-this-redesign
title: "CIP-0017 Phase 4c: redesign Cache_this off paramz"
status: Completed
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
dependencies:
- 2026-11-29_cip0017-phase4b-facade-only-mutation
spawned_tasks:
- 2026-11-29_cip0017-phase5-remove-vendor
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

- [x] `Cache_this` no longer imports paramz (`caching.py` checks observable inputs by the `add_observer` interface)
- [x] Kernel decorator uses keep their behaviour (full suite passes in check mode: 770 passed, 31 skipped)
- [x] Cache invalidation is tested after a parameter change (`GPy/testing/test_cip0017_caching.py`: lengthscale and variance changes, a direct in-place write to inducing inputs, and an optimiser step)
- [ ] `Cache_this` does not depend on the paramz observer machinery (not met: see below; moved to Phase 5)

## Implementation Notes

The paramz import is gone, but the observer hooks stay. Probed on 2026-11-29: with the hooks disabled, a direct in-place write `m.Z[0, 0] = 0.9` on a sparse GP leaves the cached `K(Z)` stale. The optimiser path stays correct without them. The observers carry in-place writes to `ObsAr` and `Param` inputs, and paramz's `ObsAr` notifies on 14 mutators.

Two designs were considered. Replacing the observers with version bumps means overriding those mutators, which is in effect replacing the array class that Phase 5 removes. The chosen option was to remove the import now, keep the hooks, and move the dependence to Phase 5 (recorded in `2026-11-29_cip0017-phase5-remove-vendor`).

Phase 4 decision 3 is therefore met for the import, not for the mechanism.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)
- Spawned: `2026-11-29_cip0017-phase5-remove-vendor` (observer dependence)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 Phase 4 was split into tasks 4a to 4e.

### 2026-11-29 (closure)

Removed the paramz import from `caching.py` (duck typed, no behaviour change). Added invalidation tests. Found that the observer hooks cannot be removed without a stale-write regression on in-place writes to inducing inputs, and recorded this in Phase 5. The acceptance criterion about the observer machinery is left unticked.
