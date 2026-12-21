---
id: "2026-12-21_cip001F-lq-default"
title: "CIP-001F — switch sparse_linalg default to lq on main (CIP-0013 step 3)"
status: "Ready"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-21"
category: "infrastructure"
related_cips: ["001F", "0013", "0011"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- sparse
- lq
- release-1.20
---

# Task: Switch the sparse_linalg default to lq on main

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

`VarDTC.__init__`, `FITC.__init__`, `var_dtc_ops.condition` and the EP sparse
path in `expectation_propagation.py` default to `sparse_linalg="stable"` on
`main`. CIP-0013 makes 1.20 the release that switches to `"lq"`. rc1 blocker:
default changes cannot land after 1.20.0.

## Acceptance Criteria

- [ ] CIP-0011 stability cells run for `stable` and `lq` on `main`; no regression for `lq`, or each one recorded and accepted in CIP-0013
- [ ] Default `"lq"` in all four places; `"stable"` still accepted and documented as the escape hatch
- [ ] Tests that pin the old default updated deliberately, not loosened
- [ ] CHANGELOG behaviour-change entry and migration note (how to get 1.16 numbers back)
- [ ] CIP-0013 implementation status ticked; CIP-0013 and REQ-0004 ready to close

## Related

- CIP: 001F, 0013, 0011

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.
