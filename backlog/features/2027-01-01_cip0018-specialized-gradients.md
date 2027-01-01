---
id: "2027-01-01_cip0018-specialized-gradients"
title: "Gradients for the specialized kernels (CIP-0018 Phase 4)"
status: "Completed"
priority: "Medium"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "features"
related_cips: ["0018"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernel
- gradients
---

# Task: Gradients for the specialized kernels (CIP-0018 Phase 4)

## Description

The `ODE_*`, integral, split and hierarchical kernels had no input gradients, and no parameter gradients of the diagonal. The basis function kernels were done in CIP-0021 Phase 5.

## Acceptance Criteria

- [x] `update_gradients_full`, `update_gradients_diag`, `gradients_X` and `gradients_X_diag` agree with finite differences for each kernel, for `X2=None` and for an `X2` of a different size
- [x] The index column need not be sorted, and an index can be absent
- [x] The covariances of the integral kernels are the same as before
- [x] `LFM1` and `DEtime` have no gradient method that does nothing
- [x] Merged to `main`

## Implementation Notes

- `ODE_UY` and `ODE_UYC` are driven by `dy/dt = s u - y / lengthscale_Y`, so the time derivative of one of their covariances is a sum of two others. No new formulas for the blocks are needed.
- The three integral kernels share a base class, `IntegratedRBF`. `K(X, X2)` is the covariance with the latent function, and `Kdiag` is the variance of the latent function, so the gradients follow that too. Calls are 40 to 70 times faster for 80 inputs, as the Python loops are gone.
- `DEtime` still needs `X2=None`, as its covariance does.
- `ODE_t` has two parameters, `a` and `c`, that its covariance does not use. Not changed.
- The tests set the gradient to an arbitrary value first. The older tests passed when a method raised `NotImplementedError` or did nothing.

## Progress Updates

### 2027-01-01

Implemented, with tests in `GPy/testing/test_cip0018_phase4_gradients.py`. Merged to `main` in #1457.
