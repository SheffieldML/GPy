---
id: "2026-11-29_eq-ode1-delay-parameter"
title: "Add per-output delay parameter delta to EQ_ODE1 (matching GPmat SIM)"
status: "Proposed"
priority: "Medium"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"
related_cips: []
owner: "Neil Lawrence"
dependencies: ["2026-11-29_eq-ode1-lndiferf-sign-bug"]
tags:
- backlog
- kernel
- eq_ode1
- lfm
- sim
- gpmat
---

# Task: Add per-output delay parameter `delay` (\(\delta_d\)) to `EQ_ODE1`

## Description

`EQ_ODE1` in `GPy/kern/src/eq_ode1.py` documents the first-order latent force ODE as:

\[\frac{\mathrm{d}y_j}{\mathrm{d}t} = \sum_{i=1}^R w_{j,i}\, u_i(t - \delta_j) - d_j y_j(t),\]

which matches GPmat's `sim` kernel (`simKernParamInit.m`, `simComputeH.m`), where each output \(j\) can have a time delay \(\delta_j\). However, in `eq_ode1.py`, `self.delay` is commented out (line 101) and is not implemented in `_Kfu`, `_Kdiag`, or the gradient methods.

Adding an optional `delay` parameter (defaulting to zeros, preserving backward compatibility) brings `EQ_ODE1` into line with its own docstring, with GPmat's `sim` kernel, and with GPc's `CSimKern` (GPc CIP-0048).

## Acceptance Criteria

- [ ] `EQ_ODE1` accepts an optional `delay` parameter (scalar or length-`output_dim` array, defaulting to zeros; backward-compatible when omitted).
- [ ] `_Kfu`, `_Kdiag`, `update_gradients_full`, `update_gradients_diag`, and `gradients_X` incorporate `delay` and compute its gradients.
- [ ] `K_fu`, `Kdiag`, and gradients with non-zero `delay` pass finite-difference gradient checks and agree with a quadrature reference of \(y_d(t) = \sum_q w_{dq} \int_0^t e^{-d_d(t-s)} u_q(s - \delta_d)\,\mathrm{d}s\).
- [ ] With `delay = 0`, outputs are bit-identical to the delay-free kernel (once `2026-11-29_eq-ode1-lndiferf-sign-bug` is fixed).

## Implementation Notes

- Depends on fixing `lnDifErf` (`2026-11-29_eq-ode1-lndiferf-sign-bug`) first so that `K_fu` and `Kdiag` are correct before adding delay shifts.
- In `y_d(t) = sum_q W[d,q] int_0^t exp(-d_d (t-s)) u_q(s - delta_d) ds`, shifting `u_q` by `delta_d` is equivalent to shifting the latent time `z` to `z + delta_d` in `K_fu`, while `Kdiag` is invariant to a constant shift of a single output's delay (since `(s - delta_d) - (s' - delta_d) = s - s'`).

## Related

- GPc CIP-0048 (`cip/cip0048.md`)
- GPmat `kern/simKernParamInit.m`, `kern/simComputeH.m`
- Dependency: `backlog/bugs/2026-11-29_eq-ode1-lndiferf-sign-bug.md`

## Progress Updates

### 2026-11-29
Task created with Proposed status alongside the `EQ_ODE1` `lnDifErf` bug task during GPc CIP-0048 Phase 0.
