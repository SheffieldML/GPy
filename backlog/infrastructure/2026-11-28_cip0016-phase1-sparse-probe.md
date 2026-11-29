---
id: 2026-11-28_cip0016-phase1-sparse-probe
title: "CIP-0016 Phase 1 — sparse probe (CIP-0010 experiment 2)"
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
- transformation-readiness
---

# Task: CIP-0016 Phase 1 — sparse probe (CIP-0010 experiment 2)

## Description

Extract the collapsed sparse objective (VarDTC with the `sparse_linalg` modes from CIP-0013) into a pure function and a conditioned-state container. Write the JAX equivalent out of package. Record value and gradient parity, `jit`, float32 behaviour and barriers in `cip/cip0016/notes/`. At the end, decide the array-namespace mechanism (alias versus JAX twins). This is the decision gate before Phase 2: if a fundamental constraint appears, stop and revise CIP-0016.

## Acceptance Criteria

- [ ] Pure sparse objective and state container extracted, with the GPy wrapper unchanged
- [ ] Out-of-package JAX equivalent with parity notes (values, gradients, jit)
- [ ] Barrier table recorded using the CIP-000F classification
- [ ] Array-namespace mechanism decided and recorded in CIP-0016
- [ ] No JAX dependency added to package metadata

## Implementation Notes

Counts as experiment 2 of the CIP-0010 readiness bar. Builds on `cip/cip000F/notes/stage2t-jax-lml.md` and the exact-GP experiment under `cip/cip000F/experiments/`. Laplace and EP stay as experiment 3, outside the bar.

## Related

- CIP: 0016

## Progress Updates

### 2026-11-28

Task created Ready after CIP-0016 Accept.

### 2026-11-28 (later)

Completed. Pure ops in `var_dtc_ops.py`, gated JAX parity tests, barrier note and namespace decision (alias via `Backend`) recorded in CIP-0016. Wrapper unchanged; no JAX dependency added.
