---
id: "2026-12-31_psi-gradient-cache"
title: "Psi-statistic gradients are cached without regard to dL_dpsi"
status: "Completed"
priority: "High"
created: "2026-12-31"
last_updated: "2026-12-31"
category: "bugs"
related_cips: []
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernel
- caching
- gradients
---

# Task: Psi-statistic gradients are cached without regard to dL_dpsi

## Description

The gradients of the psi statistics were cached with `ignore_args=(0, 2, 3, 4)`, which leaves `dL_dpsi0`, `dL_dpsi1` and `dL_dpsi2` out of the cache key. It is the same fault as the one fixed for `MLP` in 2026-12-30_mlp-gradient-cache-ignores-dl-dk.

Models with uncertain inputs, such as `BayesianGPLVM`, then gave old gradients for the kernel, the inducing inputs and `q(X)` after a change to the noise variance alone. A change to a kernel parameter, `Z` or `q(X)` cleared the cache, so optimisation of all the parameters together was not affected. It applied to `RBF`, `Linear`, every kernel that uses Gauss-Hermite quadrature, and the two GPU classes.

## Acceptance Criteria

- [x] Gradients follow `dL_dpsi`, also when it is changed in place
- [x] The gradient of a `BayesianGPLVM` is right after a change to the noise variance alone
- [x] The derivatives are still computed once for each evaluation
- [ ] The GPU classes are tested on a GPU
- [x] Merged to `main` (#1445)

## Implementation Notes

A model asks for the three groups of gradients in separate calls, and one computation gives all of them, so the result is still kept. It is used again only if the values of `dL_dpsi` are the same (`PSICOMP._cached_derivatives`).

The GPU classes use the same code. No GPU was available, so they are tested with the computation replaced.

## Progress Updates

### 2026-12-31

Fixed, with tests in `GPy/testing/test_psi_gradient_cache.py`.
