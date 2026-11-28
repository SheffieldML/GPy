---
id: 2026-11-28_cip0010-deprecation-helper
title: "CIP-0010 deprecation helper and DEPRECATIONS.md"
status: Ready
priority: High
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
- deprecation
---

# Task: CIP-0010 deprecation helper and DEPRECATIONS.md

## Description

Add `GPy.util.deprecation` (one helper for `FutureWarning` with a consistent message, category and tracking) and a checked-in `DEPRECATIONS.md` table (feature, version deprecated, replacement, GPy2 status). Migrate existing `DeprecationWarning` call sites to the helper. Lands on `main` (1.20) first.

## Acceptance Criteria

- [ ] Helper emits `FutureWarning` once, naming a replacement or 'not carried into GPy2; see CIP-0010'
- [ ] `DEPRECATIONS.md` exists with the policy and an initial table
- [ ] Tests assert each deprecated entry point warns with the documented message
- [ ] Existing `DeprecationWarning` call sites migrated

## Implementation Notes

Workstream A of CIP-0010. Deprecations to apply after the helper exists: MPI and GPU psi-statistics paths (Accept decision 3). `mcmc` and `datasets` are not deprecated yet.

## Related

- CIP: 0010

## Progress Updates

### 2026-11-28

Task created Ready after CIP-0010 Accept.
