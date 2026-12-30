---
id: "2026-12-30_cip0021-inner-product-ops"
title: "Shared functions for the inner-product kernels (CIP-0021 Phase 2)"
status: "In Progress"
priority: "High"
created: "2026-12-30"
last_updated: "2026-12-30"
category: "features"
related_cips: ["0021"]
owner: "Neil Lawrence"
dependencies: ["2026-12-30_cip0018-poly-gradients"]
tags:
- backlog
- kernel
- refactor
---

# Task: Shared functions for the inner-product kernels (CIP-0021 Phase 2)

## Description

Add `GPy/kern/src/inner_product_ops.py`, and make the `Linear`, `Poly` and `MLP` functions call it. The kernel classes do not change until Phase 3.

## Acceptance Criteria

- [x] Covariances and gradients agree with values saved before the change, to a relative 1e-12
- [x] The shared functions agree with finite differences and JAX autodiff
- [x] No measurable loss of speed
- [ ] Merged to `main`

## Implementation Notes

The shared gradient functions differ from the draft in CIP-0021 in one way. The CIP passes the partial derivatives with respect to the two norms as N×M matrices. Here the kernel passes their row and column sums, already multiplied by `dL_dK`. `MLP` and `ReLU` can form these sums from the matrix they already have, so two N×M arrays are avoided.

Kernels with one weight per dimension multiply both inputs by its square root, which makes the covariance exactly symmetric. `Linear` did this already; `MLP` now does too.

`TruncLinear` moves in Phase 3, with the base class.

## Progress Updates

### 2026-12-30

Implemented, with tests in `test_cip0021_inner_product_ops.py`.
