---
id: "2026-12-21_cip001F-deprecation-audit"
title: "CIP-001F — audit that every 1.20 deprecation warns and nothing deprecated was removed"
status: "Ready"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-21"
category: "infrastructure"
related_cips: ["001F", "0010", "0017"]
owner: "Neil Lawrence"
dependencies: ["2026-12-21_cip001F-paramz-module-warnings", "2026-11-13_cip000D-deprecate-lfm1"]
tags:
- backlog
- deprecation
- release-1.20
---

# Task: Deprecation audit for 1.20

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

1.20 is the first release in which the CIP-0010 deprecations are visible.
REQ-0003 requires that they warn and that nothing only-deprecated is removed
before GPy2.

## Acceptance Criteria

- [ ] Every `DEPRECATIONS.md` row has a test that the warning fires once from user code
- [ ] `API_INVENTORY.txt` diff between `v1.16.1` and `main` reviewed: every removed public name is either dead code under the REQ-0003 exception (recorded) or restored with a warning
- [ ] `PARAMZ_INVENTORY.txt` public subset all covered by a warning
- [ ] `LFM1` and the paramz module entries present (dependencies)

## Related

- CIP: 001F, 0010, 0017
- Files: `DEPRECATIONS.md`, `GPy/util/deprecation.py`, `API_INVENTORY.txt`, `PARAMZ_INVENTORY.txt`

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.
