---
id: "2026-12-30_ode-uy-constructor-arguments"
title: "ODE_UY ignores variance_U and lengthscale_U"
status: "Completed"
priority: "Medium"
created: "2026-12-30"
last_updated: "2026-12-30"
category: "bugs"
related_cips: []
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernel
- ode
---

# Task: ODE_UY ignores variance_U and lengthscale_U

## Description

The `ODE_UY` constructor set `variance_U` from `variance_Y`, and `lengthscale_U` from `lengthscale_Y`. The two `U` arguments had no effect. Setting the parameters after construction worked, and `ODE_UYC` was not affected.

Found when comparing GPc's kernels with GPy (GPc CIP-0070).

## Acceptance Criteria

- [x] Each constructor argument sets its own parameter
- [x] The covariance of the `U` block is `Matern32` with `variance_U` and `lengthscale_U`

## Implementation Notes

The default `variance_U` is 3.0, but the kernel started at 1.0, so `ODE_UY(2)` changes as well.

## Progress Updates

### 2026-12-30

Fixed, with a test in `GPy/testing/test_kernel.py` that also covers `ODE_UYC`.
