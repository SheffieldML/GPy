---
id: "2026-12-21_cip001F-release-validation-run"
title: "CIP-001F — saved-model fixtures, downstream live run and idiom diff for 1.20"
status: "Ready"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-21"
category: "infrastructure"
related_cips: ["001F", "001D"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- release-validation
- release-1.20
---

# Task: Release validation run for 1.20

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Finish the open CIP-001D items and use the suite to classify every
difference between 1.16.1 and `main` before rc1, then repeat on rc1 and rc2.

## Acceptance Criteria

- [ ] Saved-model fixtures generated for 1.13.2, 1.14.2, 1.15.0 and 1.16.1; all load on `main` via `GPy.load` and `pickle` (pickle path expected to warn once the paramz module warning lands)
- [ ] First live downstream run from `packages.toml`, Emukit first
- [ ] Idiom corpus 1.16.1 vs `main`: each difference listed as an intended 1.20 change (feeds release notes) or filed as an rc1-blocking bug
- [ ] Same run on rc1 and rc2; results noted in CIP-001D
- [ ] CIP-001D implementation status updated

## Related

- CIP: 001F, 001D
- Code: `release_validation/`

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.
