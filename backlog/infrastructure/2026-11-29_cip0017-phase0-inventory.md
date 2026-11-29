---
id: 2026-11-29_cip0017-phase0-inventory
title: "CIP-0017 Phase 0 paramz and observer inventory"
status: Completed
priority: High
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
owner: Neil Lawrence
dependencies: []
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 0 paramz and observer inventory

## Description

Record every use of the paramz-backed parameter layer outside the vendored package, and classify each as export, layer, internal or test. Confirm that the public subset matches `API_INVENTORY.txt`.

## Acceptance Criteria

- [x] Checked-in inventory with counts (`PARAMZ_INVENTORY.txt`)
- [x] Public subset matches `API_INVENTORY.txt` (pinned in a test)
- [x] Snapshot staleness checked in the test suite

## Implementation Notes

Script: `scripts/paramz_inventory.py`, AST-based, so strings and comments do not count. The name-based public rule misses `add_observer` reached through `GPy.core.Model.optimize(messages=True)`, and misses underscore index operations; both are recorded in CIP-0017's Phase 0 results.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Inventory landed on the `cip0017-phase0-inventory` branch with the CIP accepted. Findings and open decisions are in CIP-0017 Phase 0 results.
