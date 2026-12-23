---
id: "2026-12-21_cip001F-performance-gate"
title: "CIP-001F — pure-Python performance gate on Linux and macOS vs 1.16.1"
status: "In Progress"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-23"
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

### 2026-12-23

In Progress. Added `.github/workflows/performance-gate.yml`, which builds the
1.16.1 wheel with Cython and runs the suite against the current tree on
ubuntu-latest with conda-forge OpenBLAS and MKL (PR #1415).
`run_main_vs_branch.py` now takes `--main-python` / `--branch-python`, so the
macOS run can use an installed 1.16.1 interpreter:

```bash
python3 benchmarks/cip000E/run_main_vs_branch.py \
  --main-root . --main-python /path/to/gpy-1.16.1/bin/python \
  --branch-root . --branch-python /path/to/gpy-main/bin/python \
  --reps 5 --out-dir benchmarks/cip000E/results
```

The macOS run must be on AC power: a 1-rep smoke test on battery in Low Power
Mode gave ratios from 0.76× to 10.6×, which is noise rather than evidence.
