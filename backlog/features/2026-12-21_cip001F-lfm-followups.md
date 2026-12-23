---
id: "2026-12-21_cip001F-lfm-followups"
title: "CIP-001F — close CIP-0001: LFM kernels delivered as EQ_ODE1 / EQ_ODE2"
status: "Ready"
priority: "Medium"
created: "2026-12-21"
last_updated: "2026-12-21"
category: "features"
related_cips: ["001F", "0001"]
owner: "Neil Lawrence"
dependencies: ["2025-08-15_matlab-comparison-framework", "2026-11-13_cip000D-deprecate-lfm1"]
tags:
- backlog
- lfm
- kernels
- release-1.20
---

# Task: Close CIP-0001 (LFM kernels as EQ_ODE1 / EQ_ODE2)

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

The LFM kernels exist: `EQ_ODE1` is LFM1/SIM and `EQ_ODE2` is LFM2/DISIM
(backlog `2025-08-15_implement-lfm-kernel-core`). CIP-0001 is still Proposed.
This task tracks what remains before it can close.

## Acceptance Criteria

- [ ] MATLAB/GPmat comparison for SIM and DISIM (backlog `2025-08-15_matlab-comparison-framework`)
- [ ] Per-output delay for `EQ_ODE1` (backlog `2026-11-29_eq-ode1-delay-parameter`), if merged by the freeze; otherwise 1.20.x
- [x] Kernel docs and `GPy.kern` docstrings name them as the LFM kernels
- [x] `LFM1` deprecated (backlog `2026-11-13_cip000D-deprecate-lfm1`); correct the earlier note that `lfm1.py` was removed
- [ ] CIP-0001 status and implementation checklist updated; closed

## Related

- CIP: 001F, 0001

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.

### 2026-12-23

Two criteria were already met: the `EQ_ODE1` / `EQ_ODE2` docstrings name them
as the LFM (SIM / DISIM) kernels, and `lfm1.py` carries a 1.20 deprecation.
CIP-0001's checklist line saying LFM1 was removed is corrected. Still open: the
MATLAB/GPmat comparison (task In Progress) and the `EQ_ODE1` delay (task
Proposed; 1.20.x unless merged by the freeze). CIP-0001 stays Proposed until
those are decided.
