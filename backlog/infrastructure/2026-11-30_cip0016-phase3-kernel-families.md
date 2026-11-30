---
id: 2026-11-30_cip0016-phase3-kernel-families
title: "CIP-0016 Phase 3 — pure ops for the remaining kernel families"
status: Completed
priority: Medium
created: "2026-11-30"
last_updated: "2026-11-30"
category: infrastructure
related_cips:
- "0016"
owner: Neil Lawrence
dependencies:
- 2026-11-30_cip0016-phase3-standard-periodic
tags:
- backlog
- cip0016
- jax
---

# Task: CIP-0016 Phase 3 — pure ops for the remaining kernel families

## Description

Phase 3 extracts pure `K`, `Kdiag` and gradient functions for the kernel families. All families go in one PR. `StdPeriodic` is covered in `2026-11-30_cip0016-phase3-standard-periodic.md`. This task covers the rest:

- Stationary variants: `Cosine`, `Sinc`, `ExpQuadCosine` (including the period gradient), `RatQuad` (including the power gradient), and `ExpQuad`. These live in `GPy/kern/src/stationary_variant_ops.py`. The chain rule stays in `Stationary` (`K_of_r`, `dK_dr`, `_scaled_dist`).
- `Linear` and `Poly` in `GPy/kern/src/linear_ops.py`. `Poly` now delegates to the same module, so the `_AB` helper and its cache are gone.
- `MLP` in `GPy/kern/src/mlp_ops.py`. The `.flat` indexing is replaced by reshape, so the code traces under JAX.
- `Bias` and `White` in `GPy/kern/src/static_ops.py`. The `Static` base class, the psi statistics and `gradients_X` stay on the class.
- `Brownian` in `GPy/kern/src/brownian_ops.py`.
- `Spline` in `GPy/kern/src/spline_ops.py`.

Higher-order derivative methods stay on the classes, as in the periodic family. `Exponential`, `OU`, `Matern32` and `Matern52` already delegate `K_of_r` and `dK_dr` to `stationary_cov_ops.py` (CIP-000F Stage 2), so they need no change here. `ExpQuad` moves to `stationary_variant_ops.py` in this PR.

The NumPy default stays, so callers do not change. Values match the pre-refactor branch: a golden comparison of 127 arrays gives 126 bit-identical and one within 1e-12.

## Acceptance criteria

- [x] Each family's ops takes `backend` (rule R6), returns float64 (rule R4), and uses no `np.asarray` or `float()` on traced values.
- [x] The classes delegate `K`, `Kdiag`, and the parameter and `X` gradients to the ops.
- [x] Golden values from before the refactor match after it (`/tmp` dump, 127 arrays).
- [x] Class gradients match central finite differences of the class `K`, for every family and every ARD and `X2` case that exists.
- [x] Primitive derivatives (`cosine`, `sinc`, `expquadcos` including the period, `ratquad` including the power) match finite differences, including the sinc small-angle branch.
- [x] `ExpQuad` `K_of_r` and `dK_dr` live in `stationary_variant_ops.py` and match the closed form and finite differences.
- [x] JAX parity: `jit` of the primitives and `jax.grad` of MLP and Spline gradients match NumPy (skipped without JAX).
- [x] float32 input returns float64.
- [x] Ops audit baseline, paramz inventory and API inventory checks pass; the JAX CI job runs the new test file; ruff clean.

## Open within Phase 3

- Higher-order derivatives for `StdPeriodic`, `MLP` and `Spline`: stay on the class until a caller needs them under JAX.

## Related

- CIP: `cip/cip0016.md` (Phase 3)
- Previous: `backlog/infrastructure/2026-11-30_cip0016-phase3-standard-periodic.md`
