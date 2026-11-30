---
id: 2026-11-30_cip0016-phase3-standard-periodic
title: "CIP-0016 Phase 3 — standard periodic kernel ops (first kernel family)"
status: Completed
priority: Medium
created: "2026-11-30"
last_updated: "2026-11-30"
category: infrastructure
related_cips:
- "0016"
owner: Neil Lawrence
dependencies:
- 2026-11-29_cip0016-phase2-ops-to-rules
tags:
- backlog
- cip0016
- jax
---

# Task: CIP-0016 Phase 3 — standard periodic kernel ops

## Description

CIP-0016 Phase 3 extracts pure `K`, `Kdiag` and gradient functions for the remaining kernel families, each with parity tests. This task covers the first family, `StdPeriodic` (`GPy/kern/src/standard_periodic.py`). The other families are in `2026-11-30_cip0016-phase3-kernel-families.md`; the whole phase goes in one PR.

The scope is the core of the kernel: `K`, `Kdiag`, `gradients_X` and the parameter gradients from `update_gradients_full`. The class delegates to a new `standard_periodic_ops.py`. The higher-order derivative methods (`dK2_*`, `dK3_*`, `dK_dX`, and so on) stay on the class for now and still call the class `K`. They can move in a later step if a caller needs them under JAX.

The NumPy default stays, so callers do not change.

## Acceptance criteria

- [x] `GPy/kern/src/standard_periodic_ops.py` provides `K`, `kdiag`, `gradients_X` and `gradients_params`, each taking `backend` (rule R6).
- [x] `StdPeriodic.K`, `Kdiag`, `gradients_X` and `update_gradients_full` delegate to the ops module.
- [x] Parity tests against the class (all four ARD combinations, with and without `X2`).
- [x] Parameter and `X` gradients match central finite differences of the ops `K`, independent of the class.
- [x] JAX parity: `jit(K)`, `jax.grad` with respect to the parameters, and `gradients_X` match NumPy (skipped without JAX).
- [x] float32 input returns float64 (rule R4).
- [x] Ops audit and API inventory checks pass; ruff clean.

## Related

- CIP: `cip/cip0016.md` (Phase 3)
- Previous: `backlog/infrastructure/2026-11-29_cip0016-phase2-ops-to-rules.md`
</contents>
