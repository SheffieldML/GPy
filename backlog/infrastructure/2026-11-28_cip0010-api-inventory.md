---
id: 2026-11-28_cip0010-api-inventory
title: "CIP-0010 public API inventory script and CI diff"
status: Ready
priority: Medium
created: "2026-11-28"
last_updated: "2026-11-28"
category: infrastructure
related_cips:
- "0010"
owner: Neil Lawrence
dependencies: []
tags:
- backlog
- cip0010
- api-inventory
---

# Task: CIP-0010 public API inventory script and CI diff

## Description

Add `scripts/api_inventory.py` applying the public-API rule from Workstream B (documented / `__all__` / behavioural checklist), a checked-in snapshot, and a CI job that fails on an unrecorded diff.

## Acceptance Criteria

- [ ] Script produces a deterministic inventory
- [ ] Snapshot checked in
- [ ] CI fails on unintended API changes; intentional changes update the snapshot in the same PR

## Implementation Notes

Workstream B of CIP-0010. Feeds REQ-0001. Keep the rule in the script docstring.

## Related

- CIP: 0010

## Progress Updates

### 2026-11-28

Task created Ready after CIP-0010 Accept.
