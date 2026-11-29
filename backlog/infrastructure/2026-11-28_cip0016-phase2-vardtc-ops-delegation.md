---
id: 2026-11-28_cip0016-phase2-vardtc-ops-delegation
title: "CIP-0016 Phase 2 — kernel-agnostic VarDTC ops with gradients, then delegate"
status: Completed
priority: High
created: "2026-11-28"
last_updated: "2026-11-28"
category: infrastructure
related_cips:
- "0016"
owner: Neil Lawrence
dependencies:
- 2026-11-28_cip0016-phase1-sparse-probe
tags:
- backlog
- cip0016
- jax
- transformation-readiness
---

# Task: CIP-0016 Phase 2 — kernel-agnostic VarDTC ops with gradients, then delegate

## Description

Phase 1 showed that the collapsed sparse objective runs under NumPy and JAX from one source. This task makes it usable by the model path. In three steps:

1. Change the pure ops to take precomputed `Kmm`, `Kmn` and `Kdiag` arrays, so they work with any kernel.
2. Add the gradient outputs that `VarDTC` returns (`dL_dKmm`, `dL_dKnm`, `dL_dKdiag`, `dL_dnoise`) as pure functions, tested against the existing `VarDTC` values and against `jax.grad`.
3. Delegate `VarDTC.inference` to the ops for the qualifying case only (certain inputs, homoscedastic Gaussian noise, no mean function, no missing data), keeping the legacy path for everything else and keeping the `jitchol` retry in the wrapper. Lands on `main` (1.20) only.

## Acceptance Criteria

- [x] `condition` accepts `Kmm`, `Kmn`, `Kdiag`; no kernel code inside the ops module
- [x] Pure gradient functions match `VarDTC` (values) and `jax.grad` (gated)
- [x] `VarDTC.inference` delegates for the qualifying case; all existing sparse tests pass unchanged
- [x] Legacy path covered by a test that forces it
- [x] Posterior (`woodbury_vector`, `woodbury_inv`) and log marginal unchanged within the corpus tolerances

## Implementation Notes

See `cip/cip0016/notes/phase1-sparse-probe.md` for the barrier table and the `Backend` decision. Pros and cons of delegating were discussed on 2026-11-28; the explicit-inverse posterior and the dropped `jitchol` retry are the numerical risks to test on ill-conditioned problems.

## Related

- CIP: 0016

## Progress Updates

### 2026-11-28

Task created In Progress, stacked on the Phase 1 pull request.

### 2026-11-28
Implemented. `var_dtc_ops` is kernel-agnostic (takes Kmm/Kmn/Kdiag) and returns the VarDTC gradients; `VarDTC.inference` delegates for certain inputs, homoscedastic noise, default precision, no cached Lm/dL_dKmm and stable/lq, with a `LinAlgError` fallback to the legacy jitchol path. `VarDTC.use_pure_ops = False` forces the legacy path. `dL_dm` now lives in the ops with the corrected beta^2 scaling from #1347 (checked against `jax.grad` with respect to Y). The baseline in `scripts/ops_audit_baseline.json` gains one recorded R6 departure (the NumPy backend binds scipy).
