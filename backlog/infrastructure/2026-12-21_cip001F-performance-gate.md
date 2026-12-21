---
id: "2026-12-21_cip001F-performance-gate"
title: "CIP-001F — pure-Python performance gate on Linux and macOS vs 1.16.1"
status: "Ready"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-21"
category: "infrastructure"
related_cips: ["001F", "000E"]
owner: "Neil Lawrence"
dependencies: ["2026-11-16_cip000E-cholesky-murray-soak"]
tags:
- backlog
- performance
- cython
- release-1.20
---

# Task: Pure-Python performance gate vs 1.16.1

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Cython is removed on `main` (CIP-000E Phase 2), so the NumPy/BLAS primitives
are the only implementation in 1.20. They have been benchmarked on macOS with
Apple Accelerate only. This task extends the Cholesky Murray soak to every
Phase 1 hotspot and compares against 1.16.1 with Cython.

## Acceptance Criteria

- [ ] `benchmarks/cip000E/` run on Linux with OpenBLAS and with MKL, multicore, and on macOS: Cholesky backprop, stationary grads, coregionalize reduce, triang maps, `symmetrify`
- [ ] Each hotspot within the CIP-000E tolerance of 1.16.1, or an exception recorded in CIP-000E
- [ ] CIP-0008 / CIP-000A / CIP-000C cross-references updated for the pure-Python build (open CIP-000E item)

## Related

- CIP: 001F, 000E
- Backlog: `2026-11-16_cip000E-cholesky-murray-soak`

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.
