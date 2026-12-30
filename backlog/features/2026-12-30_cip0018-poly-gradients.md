---
id: "2026-12-30_cip0018-poly-gradients"
title: "Input and diagonal gradients for the Poly kernel (CIP-0018 Phase 1)"
status: "In Progress"
priority: "High"
created: "2026-12-30"
last_updated: "2026-12-30"
category: "features"
related_cips: ["0018"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernel
- gradients
---

# Task: Input and diagonal gradients for the Poly kernel (CIP-0018 Phase 1)

## Description

`Poly` raised `NotImplementedError` for `gradients_X`, `gradients_X_diag` and `update_gradients_diag`, so it could not be used in sparse or latent variable models.

## Acceptance Criteria

- [x] The three methods agree with finite differences, for `X2=None` and given
- [x] The functions in `linear_ops.py` agree with JAX autodiff
- [x] `checkgrad` passes for VarDTC, FITC, `GPLVM`, and a sum with a product
- [ ] Merged to `main`

## Implementation Notes

The formulas are those in CIP-0021, which will move them onto functions shared with the other inner-product kernels.

The other kernels in Phase 1 (`Brownian`, `WienerVelocity`, `Spline` and the periodic kernels) are separate work.

## Progress Updates

### 2026-12-30

Implemented, with tests in `test_kernel.py` and `test_cip0016_phase3_kernel_families_ops.py`.
