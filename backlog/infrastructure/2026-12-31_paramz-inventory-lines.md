---
id: "2026-12-31_paramz-inventory-lines"
title: "Take line numbers and totals out of the paramz inventory"
status: "Completed"
priority: "Medium"
created: "2026-12-31"
last_updated: "2026-12-31"
category: "infrastructure"
related_cips: ["0017"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- testing
- inventory
---

# Task: Take line numbers and totals out of the paramz inventory

## Description

`PARAMZ_INVENTORY.txt` recorded the line number of every use, and totals. Almost any change to the code made it stale. Two branches with current snapshots could merge without a conflict and give a stale one, as in #1445, where every test job failed.

## Acceptance Criteria

- [x] The snapshot changes when a file gains or loses a use, and not when code moves
- [x] Merging two branches with current snapshots gives a current one, unless Git reports a conflict
- [x] Line numbers and totals can still be printed
- [x] Merged to `main` (#1447)

## Implementation Notes

The snapshot has one line for each file, symbol and kind of use, with a count. `python scripts/paramz_inventory.py` prints the totals and line numbers.
