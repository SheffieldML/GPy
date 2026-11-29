---
id: 2026-11-29_cip0017-phase5-remove-vendor
title: "CIP-0017 Phase 5 remove the vendored paramz and aliases"
status: Ready
priority: Low
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
owner: Neil Lawrence
dependencies:
- 2026-11-29_cip0017-phase4-model-layer
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 5 remove the vendored paramz and aliases

## Description

Delete `_paramz`, its bootstrap script and the observer code. Deprecated names go through `GPy.util.deprecation` with a stated removal target. This phase removes user-visible surface, so it waits for a release decision.

## Acceptance Criteria

- [ ] No `paramz` string in the package
- [ ] `API_INVENTORY.txt` changes reviewed and justified
- [ ] Release decision recorded

## Implementation Notes

Pickles from 1.16 and 1.20 must still load (decision 4).

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 was accepted.
