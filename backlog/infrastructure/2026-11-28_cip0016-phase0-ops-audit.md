---
id: 2026-11-28_cip0016-phase0-ops-audit
title: "CIP-0016 Phase 0 — ops audit script and banned-import rule"
status: Ready
priority: High
created: "2026-11-28"
last_updated: "2026-11-28"
category: infrastructure
related_cips:
- "0016"
owner: Neil Lawrence
dependencies: []
tags:
- backlog
- cip0016
- jax
- audit
---

# Task: CIP-0016 Phase 0 — ops audit script and banned-import rule

## Description

Add `scripts/ops_audit.py` that walks the ops modules (`*_ops.py`, `sparse_linalg`) and reports in-place writes, global `np.random` use, framework imports (`Param`, `Parameterized`, `Cache_this`, `ObsAr`, vendored paramz), heuristic traced-value branches, and SciPy-only calls. Check in the baseline output. Add a Ruff banned-import rule for ops modules. Run work in a worktree off `main`.

## Acceptance Criteria

- [ ] Audit script runs and its baseline output is checked in
- [ ] Ruff banned-import rule covers ops modules
- [ ] CI diffs audit output and fails on new violations
- [ ] No behaviour change

## Implementation Notes

May run in parallel with Phase 1 (Accept decision 4). Rules are the eight ops-module rules in CIP-0016. JAX is tests-only; nothing here imports it.

## Related

- CIP: 0016

## Progress Updates

### 2026-11-28

Task created Ready after CIP-0016 Accept.
