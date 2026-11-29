---
id: 2026-11-28_cip0010-deprecate-mpi-gpu
title: "CIP-0010 deprecate the MPI and GPU psi-statistics paths"
status: Ready
priority: Medium
created: "2026-11-28"
last_updated: "2026-11-28"
category: infrastructure
related_cips:
- "0010"
owner: Neil Lawrence
dependencies:
- 2026-11-28_cip0010-deprecation-helper
tags:
- backlog
- cip0010
- deprecation
---

# Task: CIP-0010 deprecate the MPI and GPU psi-statistics paths

## Description

CIP-0010 Accept decision 3 deprecates the MPI and GPU code paths in 1.20. Using `GPy.util.deprecation` (added in the deprecation-helper task), add a registry entry and a `FutureWarning` for each user-facing entry point: the `mpi_comm` arguments, the `useGPU` arguments, `var_dtc_parallel`, `gpu_init`, `linalg_gpu` and the `*_gpucomp` psi-statistics modules. Identify the entry points first; do not warn from internal code paths users never call directly.

## Acceptance Criteria

- [ ] Entry points inventoried and listed in the pull request description
- [ ] Each has a `REGISTRY` row, a `DEPRECATIONS.md` row and a test asserting the warning
- [ ] Models constructed with default arguments emit no new warnings
- [ ] CHANGELOG entry added

## Implementation Notes

`GPy/testing/test_deprecation_helper.py` requires a trigger for every registry entry, so each new entry adds a trigger there.

## Related

- CIP: 0010

## Progress Updates

### 2026-11-28

Task created Ready; split out of the deprecation-helper task so the helper can land first.
