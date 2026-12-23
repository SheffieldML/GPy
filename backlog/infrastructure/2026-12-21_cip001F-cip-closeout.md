---
id: "2026-12-21_cip001F-cip-closeout"
title: "CIP-001F — verify and close the CIPs that 1.20 delivers; scope checkpoint"
status: "Ready"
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

- [ ] Verify and close CIP-0010, CIP-0016, CIP-0017 (Phase 5b stays open for GPy2; split or note), CIP-001E, CIP-001B
- [ ] CIP-0013 and REQ-0004 closed after the 1.20.0 release (both Implemented, criteria verified 2026-12-23)
- [ ] CIP-001C closed after the notebook item
- [ ] 2027-01-11 checkpoint recorded in CIP-001F: for CIP-0018, CIP-0019, CIP-001A, CIP-000B, each either on track for rc1 or moved to 1.20.x
- [ ] `cip/README.md` status table refreshed (several rows out of date)
- [ ] Closed CIPs listed by `whats-next` compressed or a compression task created

## Related

- CIP: 001F and the CIPs listed in `related_cips`

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.
