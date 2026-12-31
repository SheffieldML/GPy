---
id: "2026-12-31_cip0018-multioutput-gradients"
title: "Input and diagonal gradients for the multi-output, derivative and ODE kernels (CIP-0018 Phase 2)"
status: "In Progress"
priority: "High"
created: "2026-12-31"
last_updated: "2026-12-31"
category: "features"
related_cips: ["0018"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernel
- gradients
---

# Task: Input and diagonal gradients for the multi-output, derivative and ODE kernels (CIP-0018 Phase 2)

## Description

`EQ_ODE1`, `EQ_ODE2`, `DiffKern`, `MultioutputKern` and `MultioutputDerivativeKern` had no `gradients_X_diag`. The two ODE kernels also had no `gradients_X` for a mix of outputs and latent forces.

## Acceptance Criteria

- [x] All gradients agree with finite differences, for `X2=None` and given, and for the diagonal
- [x] The ODE kernels agree for outputs that oscillate, are overdamped, and are critically damped
- [x] `checkgrad` passes for sparse models with `VarDTC` and `FITC`
- [x] Covariances and gradients that were right before the change have the same values
- [ ] Merged to `main`

## Implementation Notes

The ODE kernels share their input gradients in `eq_ode_gradients.py`. The gradient for the time of an output comes from that for the time of the latent force, because moving both times by the same amount only changes the covariance through what happens at time zero. No new error function terms are needed.

Finite differences found errors in the existing code:

- `MultioutputDerivativeKern` used the gradient of the covariance between the base kernel and its derivative for that of the derivative with itself. It had no gradient at all for two different derivatives.
- `MultioutputKern` left out half the gradient for two different outputs with a shared covariance if `X2` was `None`.
- The ODE kernels doubled one half of the gradient for latent forces, which is only right if `dL_dK` is symmetric.
- `MultioutputKern` needed `reset_gradients`, which most kernels did not have. The base class now has it.
- `DiffKern` and its base kernel both selected the active dimensions.

Not changed: a `MultioutputDerivativeKern` with only `DiffKern` parts, and not their base kernel, still cannot be built, because `DiffKern` does not hold the parameters.

## Progress Updates

### 2026-12-31

Implemented, with tests in `test_cip0018_phase2_gradients.py`.
