---
id: "2026-11-29_eq-ode1-lndiferf-sign-bug"
title: "EQ_ODE1 lnDifErf has a sign error when 0 < z1 < z2, zeroing K_fu and Kdiag"
status: "Completed"
priority: "High"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "bugs"
related_cips: []
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernel
- eq_ode1
- lfm
- numerical
---

# Task: Fix `lnDifErf` sign error in `EQ_ODE1` (and `EQ_ODE2` critical damping NaN)

## Description

`lnDifErf(z1, z2)` in `GPy/kern/src/eq_ode1.py` computes \(\log |\mathrm{erf}(z_1) - \mathrm{erf}(z_2)|\). In the both-positive branch (`z1 > 0` and `z2 > 0`), it evaluates:

```python
diff = erfcx(z2) - erfcx(z1) * np.exp(z2**2 - z1**2)
return np.log(np.maximum(diff, 1e-300)) - z2**2
```

Since \(\mathrm{erf}(z_1) - \mathrm{erf}(z_2) = e^{-z_2^2}\mathrm{erfcx}(z_2) - e^{-z_1^2}\mathrm{erfcx}(z_1)\), this expression is positive only when \(z_1 > z_2\). When \(0 < z_1 < z_2\), `diff` is negative, `np.maximum(diff, 1e-300)` clamps it to `1e-300`, and `lnDifErf` returns roughly \(-690 - z_2^2\) instead of \(\log(\mathrm{erf}(z_2) - \mathrm{erf}(z_1))\).

In `EQ_ODE1._Kfu` and `EQ_ODE1._Kdiag`, the arguments are \(z_1 = (z - t)/\ell + \nu\) and \(z_2 = z/\ell + \nu\) (with \(\nu = B\ell / 2 > 0\)), so \(z_1 < z_2\) whenever \(t > 0\). Whenever \(z_1 > 0\) as well — which happens whenever \(z > t - B\ell^2/2\), including many entries with \(z < t\) — `lnDifErf` underflows to \(-690\) and `EQ_ODE1` silently returns `0.0` for `K_fu` and `Kdiag`.

Found while building Phase 0 reference fixtures for GPc CIP-0048 (SIM/LFM latent force kernels) against Gauss-Legendre quadrature of the model definition.

### Reproduction

```python
import numpy as np
from scipy.special import erf
from GPy.kern.src.eq_ode1 import EQ_ODE1, lnDifErf

# Direct helper failure
print("lnDifErf(0.3, 1.2) =", lnDifErf(0.3, 1.2))
print("true log|erf diff| =", np.log(abs(erf(0.3) - erf(1.2))))
# Actual:   -692.2155...
# Expected:   -0.5418...

# Kernel K_fu failure (single output, single latent force, z = 3.1 < t = 4.0)
k = EQ_ODE1(input_dim=2, output_dim=1, rank=1, W=np.array([[1.1]]),
            lengthscale=np.array([1.4]), decay=np.array([1.3]))
X_out = np.array([[4.0, 0.0]])
X_lat = np.array([[3.1, 1.0]])
print("K_fu =", k.K(X_out, X_lat))
# Actual:   [[0.]]
# Expected: [[0.6841...]]
```

### Related observation in `EQ_ODE2`

In the same Phase 0 cross-check, `EQ_ODE2` agreed with the quadrature definition to \(10^{-15}\) in the underdamped (\(C^2 < 4B\)) and overdamped (\(C^2 > 4B\)) regimes, but returned `NaN` at critical damping (\(C^2 = 4B\)) due to division by \(\omega = 0\). That can be tracked separately or fixed alongside this task.

## Acceptance Criteria

- [x] `lnDifErf(z1, z2)` handles \(0 < z_1 < z_2\) and \(z_1 < z_2 < 0\) without sign-clamping to `1e-300` (e.g. by ordering \(a = \max(z_1, z_2), b = \min(z_1, z_2)\) in the same-sign branches, or factoring out the smaller magnitude so the exponential argument is always \(\le 0\)).
- [x] `EQ_ODE1` `K_fu`, `Kdiag`, and parameter gradients match quadrature / finite differences across both \(z_1 < z_2\) and \(z_1 > z_2\), including \(z > t - B\ell^2/2\).
- [x] Unit tests cover `lnDifErf` for all sign and ordering combinations and `EQ_ODE1` against a quadrature reference.

## Implementation Notes

For \(z_1, z_2 > 0\), let \(a = \min(z_1, z_2)\) and \(b = \max(z_1, z_2)\); then
\[\mathrm{erf}(b) - \mathrm{erf}(a) = e^{-a^2}\bigl(\mathrm{erfcx}(a) - \mathrm{erfcx}(b)e^{a^2 - b^2}\bigr),\]
where \(a^2 - b^2 \le 0\) so the exponential never overflows and the difference is non-negative. The both-negative case follows by symmetry (\(\mathrm{erf}(-x) = -\mathrm{erf}(x)\)).

## Related

- GPc CIP-0048 (`cip/cip0048.md`, Phase 0 Findings)

## Progress Updates

### 2026-11-29
Task created with Proposed status after discovering the bug during GPc CIP-0048 Phase 0.

### 2026-11-29 (completed)
Fixed `lnDifErf` in `GPy/kern/src/eq_ode1.py` by ordering `a = min(|z1|, |z2|)` and `b = max(|z1|, |z2|)` in the same-sign branch (using `erfcx` for `a >= 0.5` so `a^2 - b^2 < 0` and `erf(b) - erf(a)` for `a < 0.5`). Updated `GPy/testing/test_lnDifErf.py` with symmetry, all sign/ordering combinations, and `EQ_ODE1` `K_fu`/`Kdiag`/gradient checks against quadrature and finite differences. Also fixed `EQ_ODE2` critical damping (`C^2 == 4B`) NaN in `GPy/kern/src/eq_ode2.py` via 4-point symmetric Lagrange interpolation in `B` around `B_0 = C^2 / 4`, with quadrature and gradient tests in `GPy/testing/test_lfm_kernel.py`. Status updated to Completed.
