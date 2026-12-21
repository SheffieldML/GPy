---
id: "2026-11-30_logistic-basis-func-cross-grad-bugs"
title: "LogisticBasisFuncKernel.update_gradients_full has swapped operands and missing variance factor for X2 != None"
status: "Completed"
priority: "Medium"
created: "2026-11-30"
last_updated: "2026-12-21"
category: "bugs"
related_cips: ["001F"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kern
- basis_funcs
- gradients
---

# Task: Fix `LogisticBasisFuncKernel.update_gradients_full` for cross-covariance (`X2 is not None`)

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).

## Description

In `GPy/kern/src/basis_funcs.py` (`LogisticBasisFuncKernel.update_gradients_full`, lines 234–250), the `X2 is not None` (`X is not X2`) branch has two bugs in `self.slope.gradient`:

1. **Swapped operands in the second term**:
   - `ARD_slope=True` (lines 243–245):
     ```python
     self.slope.gradient = self.variance * np.einsum("ij,iq,jq->q", dL_dK, phi1, dphi2_dl) + np.einsum(
         "ij,iq,jq->q", dL_dK, phi2, dphi1_dl
     )
     ```
     `phi2` has shape `(M, Q)` and `dphi1_dl` has shape `(N, Q)`, so pairing `phi2` with `i` (length `N`) and `dphi1_dl` with `j` (length `M`) raises `ValueError: operands could not be broadcast together` whenever `N != M`, and computes the wrong contraction when `N == M`. The second term should be `np.einsum("ij,iq,jq->q", dL_dK, dphi1_dl, phi2)`.
   - `ARD_slope=False` (lines 247–249):
     ```python
     self.slope.gradient = np.sum(
         self.variance * (dL_dK * phi1.dot(dphi2_dl.T)).sum() + (dL_dK * phi2.dot(dphi1_dl.T)).sum()
     )
     ```
     `phi2.dot(dphi1_dl.T)` has shape `(M, N)` instead of `(N, M)`, raising a broadcast `ValueError` whenever `N != M` and computing the wrong product when `N == M`. It should be `dphi1_dl.dot(phi2.T)`.

2. **Missing `self.variance` factor on the second term**:
   In both the `ARD_slope=True` and `ARD_slope=False` branches above, `self.variance *` only multiplies the first term due to missing parentheses. Whenever `variance != 1.0`, the second term is unscaled and `self.slope.gradient` is silently wrong.

Found during GPc CIP-004A Phase 3d parity testing against GPy `1.16.0rc2`.

### Reproduction

```python
import numpy as np
import GPy

rng = np.random.default_rng(0)
X = rng.standard_normal((7, 1))
X2 = rng.standard_normal((5, 1))
dL_dK = rng.standard_normal((7, 5))

k = GPy.kern.LogisticBasisFuncKernel(1, centers=[-0.5, 0.8], variance=0.9, slope=[1.4, 0.6], ARD=False, ARD_slope=True)
# Raises ValueError: operands could not be broadcast together with remapped shapes
k.update_gradients_full(dL_dK, X, X2)
```

## Acceptance Criteria

- [ ] `LogisticBasisFuncKernel.update_gradients_full(dL_dK, X, X2)` succeeds when `X.shape[0] != X2.shape[0]` for both `ARD_slope=True` and `ARD_slope=False` (and `ARD=True` / `ARD=False`).
- [ ] `self.variance` multiplies both terms of `self.slope.gradient`.
- [ ] Finite-difference gradient check passes for `LogisticBasisFuncKernel` with `X2 is not None` (`N != M` and `N == M`) and `variance != 1.0`.
- [ ] Existing kernel tests pass.

## Implementation Notes

Fix lines 242–249 of `GPy/kern/src/basis_funcs.py` to:

```python
if self.ARD_slope:
    self.slope.gradient = self.variance * (
        np.einsum("ij,iq,jq->q", dL_dK, phi1, dphi2_dl)
        + np.einsum("ij,iq,jq->q", dL_dK, dphi1_dl, phi2)
    )
else:
    self.slope.gradient = np.sum(
        self.variance
        * ((dL_dK * phi1.dot(dphi2_dl.T)).sum() + (dL_dK * dphi1_dl.dot(phi2.T)).sum())
    )
```

## Related

- GPc CIP-004A Phase 3d (`python/tests/test_cip004a_phase3_gpy_parity.py`)

## Progress Updates

### 2026-11-30
Task created with Proposed status from GPc CIP-004A Phase 3d parity testing.

### 2026-12-21
Fixed under CIP-001F: for `X2 is not None` the slope gradient is `variance * (dL_dK . phi1 . dphi2 + dL_dK . dphi1 . phi2)`, with the `variance` factor applied to both terms and `dphi1` paired with `phi2`. Finite-difference tests cover N = M and N != M, `variance` 1 and 0.9, and every `ARD` / `ARD_slope` combination (`GPy/testing/test_cip001F_bug_fixes.py`); they fail on the previous code.
