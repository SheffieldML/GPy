---
id: "2026-12-31_cip0021-basis-functions"
title: "Basis function kernels on the inner-product base class (CIP-0021 Phase 5)"
status: "In Progress"
priority: "High"
created: "2026-12-31"
last_updated: "2026-12-31"
category: "features"
related_cips: ["0021"]
owner: "Neil Lawrence"
dependencies: ["2026-12-30_cip0021-inner-product-class"]
tags:
- backlog
- kernel
- refactor
---

# Task: Basis function kernels on the inner-product base class (CIP-0021 Phase 5)

## Description

Move `BasisFuncKernel` and its subclasses onto the internal `InnerProduct` class. Each is a linear kernel on its basis functions.

## Acceptance Criteria

- [x] Covariances and variance gradients are unchanged
- [x] `LogisticBasisFuncKernel` sets its slope gradient in `update_gradients_diag`
- [x] `gradients_X` and `gradients_X_diag` match finite differences, and the kernels work in sparse models
- [x] `Kdiag` does not build the full covariance
- [x] A custom subclass that defines only `_phi` still works for full regression
- [ ] Merged to `main`

## Progress Updates

### 2026-12-31

Implemented, with tests in `test_cip0021_basis_functions.py`.
