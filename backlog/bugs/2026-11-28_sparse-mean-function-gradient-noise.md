---
id: "2026-11-28_sparse-mean-function-gradient-noise"
title: "VarDTC mean-function gradient (dL_dm) is wrong unless noise variance is 1"
status: "Completed"
priority: "High"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "bugs"
related_cips: ["0007"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- sparse-gp
- var-dtc
- mean-function
- gradients
---

# Task: Fix VarDTC `dL_dm` scaling for mean-function gradients

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).

## Description

GitHub issue #1343. `SparseGPRegression` with a `mean_function` returns the wrong gradient for the mean-function parameters whenever the Gaussian noise variance is not 1. Kernel, noise and inducing-input gradients and the log likelihood are correct; only `grad_dict["dL_dm"]` is affected.

At noise variance 0.1 the analytic gradient is 155.77 against a finite difference of 0.3015; at 0.01 it is 1713.18 against 0.1575. The error grows as the noise variance falls, so optimising a mean function in a sparse model with realistic noise misbehaves. `Linear` and `Additive` mappings and multi-output models are also affected.

### Cause

In `VarDTC.inference` (`GPy/inference/latent_function_inference/var_dtc.py`, line ~212):

```python
dL_dm = -_LBi_Lmi_psi1.T.dot(_LBi_Lmi_psi1.dot(VVT_factor)) + VVT_factor
```

`VVT_factor` is `precision * (Y - mean)`, but `_LBi_Lmi_psi1` is built from the unscaled `psi1`. The exact derivative of the Titsias bound with respect to the mean is `beta (r - K_fu A^-1 K_uf beta r)` with `A = K_uu + beta K_uf K_fu`, so the correction term needs `beta^2` and the code has `beta^1`. The two agree at `beta = 1`, which hides the bug.

### Proposed fix (from the issue)

```python
dL_dm = -precision * _LBi_Lmi_psi1.T.dot(_LBi_Lmi_psi1.dot(VVT_factor)) + VVT_factor
```

The issue reports analytic and finite-difference gradients then agree to six digits at noise variances 1, 0.1 and 0.01, and for a 2-input, 2-output `Additive(Linear, Constant)` mean function.

## Acceptance Criteria

- [x] Regression test in `GPy/testing` comparing `m.gradient` for mean-function parameters with finite differences at noise variance other than 1 (at least 0.1 and 0.01)
- [x] Test covers `Constant`, `Linear` and `Additive` mappings and a multi-output case
- [x] Test fails on `main` and passes after the fix
- [x] `var_dtc.py` fixed; check for the same pattern in other inference code paths that build `dL_dm` (for example `VarDTC_minibatch`, FITC/DTC variants, posterior-sampling paths)
- [x] Existing sparse GP, mean-function and inference tests still pass

## Implementation Notes

- Verify the derivation independently of the issue before applying the one-line change.
- Reproducer is in the issue; reuse it as the basis for the test.
- The issue author offers a PR with fix and test.

## Related

- CIP: 0007
- GitHub Issue: #1343
- Origin: cross-check of GPc mean functions (CIP-0042) against GPy

## Progress Updates

### 2026-11-28
Task created from issue #1343 with Ready status. Not yet started.

### 2026-11-28 (fix)
Derivation confirmed: the Woodbury correction needs `beta^2`; `VVT_factor` carries one `beta`, so the correction term needs one more. Applied the issue's one-line change in `VarDTC.inference`. Mean functions are rejected with heteroscedastic noise there, so `precision` is a scalar. No other inference code builds `dL_dm` from a Woodbury term (a grep shows only exact Gaussian, EP, Student-t, SVGP and TP paths, none with this pattern).

Added `TestSparseMeanFunctionGradient` in `GPy/testing/test_meanfunc.py`: central finite differences of the log likelihood against the analytic mean-function gradient at noise variance 1, 0.1 and 0.01 for `Constant`, `Linear`, and a 2-input 2-output `Additive(Linear, Constant)`. The tests fail on `main` and pass with the fix. `m.checkgrad` proved flaky at noise 0.01, so the test uses its own deterministic finite difference. `test_meanfunc.py` and `test_inference.py` pass (22 tests).
