---
id: "2026-11-29_negative-exponent-sign-error"
title: "NegativeExponent has a sign error in gradfactor and finv, and log_jacobian is NaN"
status: "Proposed"
priority: "Medium"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "bugs"
related_cips: ["0017"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- parameterization
- transforms
- paramz
---

# Task: `NegativeExponent` sign error in `gradfactor` and `finv`, and NaN `log_jacobian`

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).

## Description

`NegativeExponent` in the vendored paramz transforms (`GPy/core/parameterization/_paramz/transformations.py`) maps an unconstrained `u` to `f(u) = -exp(u)`. It inherits `Exponent` and negates the results, but the negation is wrong in two places, and `log_jacobian` is inherited without the sign change:

- `gradfactor(f, df)` returns `-(df * f)`. The derivative `df/du` is `f`, so the correct factor is `df * f` (no negation).
- `finv(f)` returns `-log(-f)`. The inverse is `log(-f)`.
- `log_jacobian(f)` is inherited from `Exponent` as `log(f)`. For a negative `f` that is `NaN`. The Jacobian term should be `log|f|` (that is, `log(-f)`).

Because the optimiser uses `gradfactor` through paramz's `_transform_gradients`, any model that constrains a parameter with `NegativeExponent` gets the wrong gradient sign. Its `optimizer_array` is also mapped to the wrong values by `finv` when a value is set.

Found while writing the CIP-0017 Phase 3 tests (`GPy/testing/test_cip0017_priors_constraints.py`). Those tests mark the `NegativeExponent` cases as strict `xfail` with a pointer to this file. Remove the marks when the bug is fixed.

### Reproduction

```python
import numpy as np
from GPy.core.parameterization._paramz.transformations import NegativeExponent

u = np.array([-0.5, 0.3, 1.2])
t = NegativeExponent()
f = t.f(u)
h = 1e-6
fd = (t.f(u + h) - t.f(u - h)) / (2 * h)
print(fd)                          # [-0.607 -1.350 -3.320]  correct df/du
print(t.gradfactor(f, np.ones(3))) # [ 0.607  1.350  3.320]  wrong sign
print(t.finv(f) - u)               # [ 1.0   -0.6   -2.4 ]   should be all zero
print(t.log_jacobian(f))           # [nan nan nan] with a RuntimeWarning
```

## Acceptance Criteria

- [ ] `NegativeExponent.gradfactor` equals the finite-difference derivative of `f` times the input gradient
- [ ] `NegativeExponent.finv(f(u)) == u`
- [ ] `NegativeExponent.log_jacobian` is finite, and equals `log(-f)` (the log of the Jacobian magnitude)
- [ ] The three `xfail` marks in `GPy/testing/test_cip0017_priors_constraints.py` (`NEGATIVE_EXPONENT_BUG`) are removed and the tests pass
- [ ] Existing parameterization, prior and transform tests pass
- [ ] CHANGELOG entry; results change only for models that use `NegativeExponent`

## Implementation Notes

- The fix belongs in the vendored paramz copy while the optimiser still uses it (until CIP-0017 Phase 4). Phase 5 removes the vendored copy.
- Check whether any GPy code path or test depends on the current sign before changing it. A search of the non-test source found no use of `NegativeExponent` outside the transform list and `transformations.py` re-exports.
- Open decision for Neil: fix now as a small separate change, or defer to Phase 5 and keep the xfail marks until then.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)
- Test file: `GPy/testing/test_cip0017_priors_constraints.py`

## Progress Updates

### 2026-11-29

Created with Proposed status after the Phase 3 transform tests showed the sign and NaN errors. The tests were marked as strict `xfail` rather than fixed in the Phase 3 commit, because the fix changes optimiser behaviour for models that use this transform.
