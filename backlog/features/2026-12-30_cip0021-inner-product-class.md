---
id: "2026-12-30_cip0021-inner-product-class"
title: "Internal base class for the inner-product kernels (CIP-0021 Phase 3)"
status: "Completed"
priority: "High"
created: "2026-12-30"
last_updated: "2026-12-31"
category: "features"
related_cips: ["0021"]
owner: "Neil Lawrence"
dependencies: ["2026-12-30_cip0021-inner-product-ops"]
tags:
- backlog
- kernel
- refactor
---

# Task: Internal base class for the inner-product kernels (CIP-0021 Phase 3)

## Description

Add an internal `InnerProduct` class in `GPy/kern/src/inner_product.py`, and move `Linear`, `Poly`, `MLP` and `TruncLinear` onto it.

## Acceptance Criteria

- [x] Covariances and gradients of the four kernels are unchanged, with and without `active_dims`
- [x] Gradients follow `dL_dK`, also when it is changed in place
- [x] `TruncLinear` does not build N×M×Q arrays
- [x] The class is not exported from `GPy.kern`
- [x] Merged to `main`

## Implementation Notes

`TruncLinear` supplies a feature map, `[max(0, x - delta), max(0, delta - x)]`. Its gradient for `delta` follows from the input gradients.

`TruncLinear(variances=...)` without `delta` gave a covariance of nan. `delta` is now zero by default.

`TruncLinear_inf` and `LinearFull` stay on `Kern`, as decided in the CIP.

## Progress Updates

### 2026-12-30

Implemented, with tests in `test_cip0021_inner_product_class.py`.

### 2026-12-31

Merged in #1443.
