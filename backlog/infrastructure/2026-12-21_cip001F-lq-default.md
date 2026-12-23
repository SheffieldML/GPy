---
id: "2026-12-21_cip001F-lq-default"
title: "CIP-001F — switch sparse_linalg default to lq on main (CIP-0013 step 3)"
status: "Completed"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-23"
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

- [x] CIP-0011 stability cells run for `stable` and `lq` on `main`; no regression for `lq`, or each one recorded and accepted in CIP-0013
- [x] Default `"lq"` in all four places; `"stable"` still accepted and documented as the escape hatch
- [x] Tests that pin the old default updated deliberately, not loosened
- [x] CHANGELOG behaviour-change entry and migration note (how to get 1.16 numbers back)
- [x] CIP-0013 implementation status ticked; CIP-0013 and REQ-0004 ready to close (both set to Implemented; closing waits for the 1.20.0 release)

## Related

- CIP: 001F, 0013, 0011

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.

### 2026-12-21 (implemented)

Default is `lq` in `VarDTC`, `FITC`, `var_dtc_ops.condition` and `condition_with_gradients`; `EPDTC` inherits it from `VarDTC`. The `numerical_stability/` suite passes under both defaults (408 passed) with no change in outcomes, and the `release_validation` idioms and persistence fixtures pass under both (59 passed). The one test that pinned the default (`test_sparse_linalg_property_aliases`) now asserts `lq`; new tests cover the default in every constructor, dicts without the key loading as `stable`, `EPDTC` dict round trip, and `lq` against `stable` on a default model. `EPDTC.to_dict` now stores `sparse_linalg` (it did not before). Last criterion (CIP-0013 / REQ-0004 close) waits for the 1.20.0 release; GPc cross-check not run.

### 2026-12-23

Housekeeping done. REQ-0004's seven acceptance criteria were verified against `main` and
ticked; REQ-0004 and CIP-0013 are now Implemented. Findings recorded in both: DTC was never
taken into scope; `legacy` is accepted but unimplemented; GPc ships `stable` as its default
where GPy 1.20 ships `lq`; `FITC` has no `to_dict`. The GPc cross-check of tokens is done
(they match). All criteria are met, so the task is Completed; the remaining closure of
CIP-0013 and REQ-0004 is tracked under the CIP closeout task.
