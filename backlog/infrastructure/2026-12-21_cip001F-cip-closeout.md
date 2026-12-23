---
id: "2026-12-21_cip001F-cip-closeout"
title: "CIP-001F — verify and close the CIPs that 1.20 delivers; scope checkpoint"
status: "In Progress"
priority: "Medium"
created: "2026-12-21"
last_updated: "2026-12-23"
category: "infrastructure"
related_cips: ["001F", "0010", "0016", "0017", "001E", "001B", "001C", "0013", "0018", "0019", "001A", "000B"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- cip-closeout
- release-1.20
---

# Task: Verify and close CIPs delivered by 1.20; scope checkpoint

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Several CIPs are Implemented but not verified, and the feature CIPs need a
go/no-go for 1.20.0 at the 2027-01-11 checkpoint.

## Acceptance Criteria

- [x] Verify and close CIP-0010, CIP-0016, CIP-0017 (Phase 5b stays open for GPy2; split or note), CIP-001E, CIP-001B (done 2026-12-23; 001E was already Closed)
- [ ] CIP-0013 and REQ-0004 closed after the 1.20.0 release (both Implemented, criteria verified 2026-12-23)
- [ ] CIP-001C closed after the notebook item
- [ ] 2027-01-11 checkpoint recorded in CIP-001F: for CIP-0018, CIP-0019, CIP-001A, CIP-000B, each either on track for rc1 or moved to 1.20.x
- [x] `cip/README.md` status table: superseded. The file is a gitignored VibeSafe system file that updates overwrite, and the frontmatter is the source of truth (the table is out of date for 20 of 31 CIPs and omits 0015, 0017, 0018, 0019 and 001A)
- [ ] Closed CIPs listed by `whats-next` compressed or a compression task created

## Related

- CIP: 001F and the CIPs listed in `related_cips`

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.

### 2026-12-23

Verified CIP-0010, 0016, 0017, 001B and 001E on `main` at `6c18aee5`: 674 tests pass (JAX
parity included, none skipped), `ops_audit --check`, `ruff-ops`, `api_inventory --check` and
`paramz_inventory --check` are clean, and CIP-001B's two halves were checked directly against
the published 1.16.1 (FutureWarning and continue) and `main` (ValueError). 0010, 0016, 0017
and 001B are now Closed, each with a dated verification note. 0010 and 0017 close with
items explicitly deferred to GPy2 (successor API probe, corpus expansion, paramz removal).

Open from this step:
- CIP-001E: the CVE ID is not yet assigned; it goes in the 1.20.0 release notes when it is (tracked in the release-notes task). `SECURITY.md` lists 1.16.x as the supported line and needs 1.20.x added at release.
- Closed CIPs are still `compressed: false`: 0010, 0016, 0017, 001B, 001E. Compression into formal docs has not been decided.
- Not in this task's list but out of date: 000E, 000F (In Progress, work landed), 0011, 0012, 0013 (Implemented), 001D (In Progress). 0013 closes after the release.
