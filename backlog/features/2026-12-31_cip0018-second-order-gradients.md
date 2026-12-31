---
id: "2026-12-31_cip0018-second-order-gradients"
title: "Second-order input gradients (CIP-0018 Phase 3)"
status: "In Progress"
priority: "Medium"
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

# Task: Second-order input gradients (CIP-0018 Phase 3)

## Description

`gradients_XX` and `gradients_XX_diag` give the covariance between derivatives of the function, which `GP.predict_jacobian` uses. Only `RBF`, `Linear`, the static kernels and sums had them.

## Acceptance Criteria

- [x] The gradients agree with finite differences of the covariance, for different and equal inputs
- [x] The functions in the `*_ops.py` modules agree with JAX autodiff
- [x] `predict_jacobian` agrees with finite differences of the posterior for every kernel in the phase
- [x] Values for `RBF` are the same as before, apart from the fix below
- [ ] Merged to `main`

## Implementation Notes

- A stationary kernel now only needs `dK2_drdr`. Its value at zero gives the diagonal.
- `Exponential` and `OU` raise `NotImplementedError` where two inputs are equal. The second derivative is infinite there, and the functions of these kernels have no derivative.
- `InnerProduct` has the gradients for its subclasses, given the second derivatives of the covariance. `MLP` and `Poly` supply them. `ReLU` does not yet: the terms are infinite where the inputs are parallel, and only their sum is finite, so it needs its own expression.
- `Prod` calls `gradients_X` of each part once per input to get the first derivatives. The parts need no new methods.
- `Stationary.gradients_XX` treated only the diagonal of the covariance as equal inputs if `X2` was `None`, so a repeated row of `X` gave a wrong value for `RBF`.

## Progress Updates

### 2026-12-31

Implemented, with tests in `test_cip0018_phase3_second_order.py` and `test_cip0016_phase3_kernel_families_ops.py`.
