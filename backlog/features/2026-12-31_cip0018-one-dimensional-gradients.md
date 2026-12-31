---
id: "2026-12-31_cip0018-one-dimensional-gradients"
title: "Input and diagonal gradients for the one-dimensional kernels (CIP-0018 Phase 1)"
status: "In Progress"
priority: "High"
created: "2026-12-31"
last_updated: "2026-12-31"
category: "features"
related_cips: ["0018"]
owner: "Neil Lawrence"
dependencies: ["2026-12-30_cip0018-poly-gradients"]
tags:
- backlog
- kernel
- gradients
---

# Task: Input and diagonal gradients for the one-dimensional kernels (CIP-0018 Phase 1)

## Description

`Brownian`, `WienerVelocity`, `Spline` and the periodic kernels raised `NotImplementedError` for `gradients_X`, `gradients_X_diag` and `update_gradients_diag`. This is the rest of Phase 1, after `Poly`. The aperiodic Matérn kernels are included because they are built from the periodic ones.

## Acceptance Criteria

- [x] The three methods agree with finite differences, for `X2=None` and given, and with `active_dims`
- [x] The functions for `Brownian`, `WienerVelocity` and `Spline` agree with JAX autodiff
- [x] `checkgrad` passes for `SparseGPRegression` and `GPLVM`
- [x] Existing values agree with those from before the change, apart from the fixes below
- [ ] Merged to `main`

## Implementation Notes

The tests with a lower limit other than 0 found errors in the existing gradient for the period:

- `PeriodicMatern52` had a scalar in place of a matrix for one of the terms at the lower limit, and half of the others. Both only matter if `lower` is not 0.
- `PeriodicMatern32` and `PeriodicMatern52` tested for `nan` where the two frequencies are equal, but the value is infinite if `lower` is negative, and the gradient was then `nan`. `PeriodicExponential` tested for both.

The three classes now share one function for this integral, and the base class has all gradients for the kernel. A subclass gives only the gradients of its Gram matrix.

`AperiodicMatern32` and `AperiodicMatern52` passed `active_dims` to the periodic kernel inside them, so the inputs were selected twice.

The periodic kernels stay outside the `*_ops.py` modules: their Gram matrix is computed when the parameters change, and moving that is separate work for CIP-0016.

## Progress Updates

### 2026-12-31

Implemented, with tests in `test_cip0018_phase1_gradients.py` and `test_cip0016_phase3_kernel_families_ops.py`.
