---
id: "2026-12-21_cip001F-performance-gate"
title: "CIP-001F — pure-Python performance gate on Linux and macOS vs 1.16.1"
status: "In Progress"
priority: "High"
created: "2026-12-21"
last_updated: "2027-01-01"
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
- [ ] Whole models within the limit of 1.16.1 through gp-scuderia, on Linux and macOS, or an exception recorded in CIP-000E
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

Linux results from run 51344628130 (OpenBLAS job 158627127273, MKL job
158627127314) are in CIP-000E, "Linux gate run". The gate fails on two
counts, with no exception recorded yet:

- coregionalize `K`: 6.90× / 3.18× (OpenBLAS) and 3.53× / 2.42× (MKL) at
  N=2000 / 5000.
- SparseGP objective / gradients at N=2000, M=100: 1.38× / 1.42× (OpenBLAS)
  and 1.43× / 1.42× (MKL). On macOS these were 0.92 / 0.94, so the cause is
  probably a Linux-specific primitive. Not yet identified.

The workflow reports ratios but does not fail on them, so a green check does
not mean the gate passed. Remaining: a fix or an exception for each failure,
and the macOS run on AC power.

### 2027-01-01

Added the `models` job to `.github/workflows/performance-gate.yml`, which pairs
1.16.1 from PyPI with the tree through gp-scuderia. Unlike the hotspot job, it
fails when a case is over its limit. It has not run on GitHub yet.

Its steps were run on macOS (results in CIP-001F, "Performance gate"). Sparse
models fail at 1.34× to 1.53×. Switching the tree back to
`sparse_linalg="stable"` gives 1.01× to 1.07×, so the LQ default is the cause
there. The tree in the 2026-12-23 Linux run also had the LQ default, so this
probably explains its unidentified 1.4× SparseGP result; a Linux run with
`stable` would confirm it. GPLVM is 1.07× to 1.10×, not yet explained.

Linux has now run twice. Before the faster LQ path, sparse models were 1.16× to
1.31×. After it (run 53165601735), VarDTC is 1.02× to 1.06× and passes, and FITC
is 1.06× to 1.12× and does not. See `2027-01-01_cip001F-sparse-lq-speed`.

The GPLVM excess came from the benchmark, not GPy. It is fixed in gp-scuderia
(SheffieldML/gp-scuderia#37), and the job now pins that version. On macOS the
ratio goes from 1.08–1.11× to 1.00–1.02×.

Remaining: a Linux run with the new pin; the cause of the FITC excess on Linux, or
an exception; starting the job when GPy's own code changes, since it now runs only
when its own files do; the decision on 2027-01-11 whether this gate blocks rc1.
