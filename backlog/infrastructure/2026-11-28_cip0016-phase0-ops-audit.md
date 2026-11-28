---
id: 2026-11-28_cip0016-phase0-ops-audit
title: "CIP-0016 Phase 0 — ops audit script and banned-import rule"
status: Completed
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

- [x] Audit script runs and its baseline output is checked in
- [x] Ruff banned-import rule covers ops modules
- [x] CI diffs audit output and fails on new violations
- [x] No behaviour change

## Implementation Notes

May run in parallel with Phase 1 (Accept decision 4). Rules are the eight ops-module rules in CIP-0016. JAX is tests-only; nothing here imports it.

## Related

- CIP: 0016

## Progress Updates

### 2026-11-28

Task created Ready after CIP-0016 Accept.

### 2026-11-28 (later)

Completed. `scripts/ops_audit.py` audits 7 ops modules (`*_ops.py` plus
`sparse_linalg`) against rules R1-R7 and records a baseline of 10 findings
(6 in-place writes, 3 linalg-wrapper imports, 1 dict return). `--check` fails on
any new finding; framework imports (R2) always fail. `ruff-ops.toml` bans
`paramz` and `GPy.core.parameterization*` in ops modules (absolute and relative
forms). Both run in the CI lint job. Tests: `GPy/testing/test_cip0016_ops_audit.py`.
