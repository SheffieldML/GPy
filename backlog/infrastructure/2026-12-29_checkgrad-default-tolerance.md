---
id: "2026-12-29_checkgrad-default-tolerance"
title: "Replace the 1e-3 checkgrad default with a tolerance derived from finite-difference error"
status: "Proposed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "infrastructure"
related_cips: ["0011", "001D"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- checkgrad
- gradients
- testing
- tolerance
---

# Task: Replace the 1e-3 checkgrad default with a tolerance derived from finite-difference error

## Description

`Model.checkgrad` accepts a relative error of 1e-3, or an absolute difference below 1e-3. That is loose enough to hide real errors. GPc shipped sparse gradients wrong by up to about 5e-4 (SheffieldML/GPc#285), and an error of that size passes the default check.

Measured on 1.20.0.dev0 with RBF models (dense, N=200, 3 parameters; sparse, N=1000, M=20, 23 parameters):

| Check | Dense | Sparse |
|---|---|---|
| Finite-difference error at the default step, 1e-6, relative to the gradient norm | 1.5e-10 | 1.0e-9 |
| Gradient wrong by 9e-4 passes the default | yes | yes |
| Gradient wrong by 5e-4 passes at 1e-5 | no | no |
| Correct gradient passes at 1e-5 and at 1e-6, 20 random directions each | 20/20 | 20/20 |

**Use a tolerance framework, not another fixed number.** `lawrennd/qig-code` CIP-0004 groups tolerances by the source of the error and gives each a derivation (`tests/tolerance_framework.py`). Its category for analytic against finite-difference results, `D_numerical`, is rtol 1e-5 and atol 1e-5. GPc uses the same idea in its numerical stability suite (GPc CIP-001A, category `D_fd`).

## Acceptance Criteria

- [ ] The tolerance is derived from truncation and rounding error, and the derivation is written down
- [ ] The `checkgrad` calls in `GPy/testing` are run at the proposed tolerance, and each failure is recorded as a gradient bug or an ill-conditioned model
- [ ] Models that need a wider tolerance state the reason beside the call
- [ ] The rule handles entries near zero: an absolute floor, or an error relative to the gradient norm
- [ ] Decision recorded on the public default: tighten it, with a changelog entry and a release chosen under the deprecation policy, or keep 1e-3 and use a strict check in the tests
- [ ] The decision is agreed with GPc, whose `checkgrad` follows GPy's interface

## Implementation Notes

- For a central first difference with step h, truncation error is O(h²) and rounding error is about ε|f|/h, so the budget depends on the size of the objective as well as the step.
- qig derives 1e-5 for second differences, where rounding grows as 1/h². Gradients are first differences, so 1e-5 is a safe start and could be tightened.
- Do not apply a relative tolerance entry by entry without a floor. In the sparse model above, the worst single entry has a relative error of 6.4e-3 although the gradient is correct.
- The check passes if **either** the ratio or the difference is within tolerance, so large errors in small gradients also pass. Without `verbose`, it tests one random direction, so errors in different parameters can cancel.
- `GPy/testing` has more than 200 `checkgrad` calls. `test_tp.py` already passes tolerances of 1e-2 and 2e-1, which should be explained or fixed.
- Never loosen a tolerance to hide a failure.
- `checkgrad` is public, so a tighter default can make users' own checks fail. This does not need to hold up 1.20.0.

## Related

- CIP: 0011 (numerical stability suite), 001D (release validation)
- SheffieldML/GPc: backlog task `2026-12-29_checkgrad-tolerance`, CIP-0069, CIP-001A, #285
- `lawrennd/qig-code`: CIP-0004, `tests/tolerance_framework.py`

## Progress Updates

### 2026-12-29

Task created with Proposed status.
