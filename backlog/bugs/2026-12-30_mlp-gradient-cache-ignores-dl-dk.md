---
id: "2026-12-30_mlp-gradient-cache-ignores-dl-dk"
title: "MLP gradients are cached without regard to dL_dK"
status: "Completed"
priority: "High"
created: "2026-12-30"
last_updated: "2026-12-30"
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

# Task: MLP gradients are cached without regard to dL_dK

## Description

`MLP._comp_grads` and `_comp_grads_diag` were cached with `ignore_args=(1,)`, which leaves `dL_dK` out of the cache key. A second call with the same inputs and kernel parameters, but a different `dL_dK`, returned the first result.

In a model this happens when something other than the kernel changes, such as the noise variance. The kernel and inducing-input gradients then stay at their old values, in dense and sparse models. A change to a kernel parameter clears the cache, so ordinary optimisation was not affected.

Found when comparing gradients with GPc (GPc CIP-0069).

## Acceptance Criteria

- [x] Gradients follow `dL_dK`
- [x] The kernel gradient of a model is right after a change to the noise variance alone

## Implementation Notes

The cache is removed, not keyed on `dL_dK`. Arrays are keyed by identity, so a `dL_dK` changed in place would still give an old result.

## Progress Updates

### 2026-12-30

Fixed, with tests in `GPy/testing/test_kernel.py`.
