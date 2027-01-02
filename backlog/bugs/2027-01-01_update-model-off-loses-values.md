---
id: "2027-01-01_update-model-off-loses-values"
title: "A parameter set while updates are off is lost when they are switched back on"
status: "In Progress"
priority: "High"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "bugs"
related_cips: ["001F"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- parameterization
- data-loss
---

# Task: A parameter set while updates are off is lost when they are switched back on

## Description

```python
m.update_model(False)
m.Gaussian_noise.variance = 0.05   # reads 0.05
m.update_model(True)               # reads 1.0 again
```

There is no error or warning. It affects every model and every parameter set by attribute or by index. It is in 1.16.1 (through `paramz` 0.10.0) and on `main`. Setting by regular expression (`m['.*variance'] = 0.05`) is not affected.

## Acceptance Criteria

- [x] A value set while updates are off is kept when they are switched on, for nested, constrained and fixed parameters, and the model equals one that was set with updates on
- [x] The value survives `optimize`, `set_XY` and `set_Z`, which switch updates on themselves
- [x] `m[:] = values` followed by setting part of one parameter keeps both
- [x] No observer is called while updates are off
- [ ] Merged to `main`, and the 1.16 fix to `release/1.16`

## Implementation Notes

A `Param` and the `param_array` of its parents are separate memory, kept equal by copying. (They shared memory until NumPy 2 stopped `ndarray` buffers from being rebound.) The copy from a `Param` to its parents was made by the observer that tells the parent about a change, and observers do not run while updates are off. Switching updates on copies `param_array` into each `Param`, so the old value came back.

While updates are off, a `Param` now copies its values into its parents without calling any observer, and values written to `param_array` (`m[:] = ...`, `optimizer_array`, `constrain`) are copied into the `Param` objects. Switching updates on skips parts that are fixed; it no longer does so if their values changed in the meantime, because their cached covariance would be out of date.

Not changed:

- With updates *on*, `m[:] = values` does not reach the parameters of a kernel that is completely fixed.

`release/1.16` has the same bug, in `paramz` 0.10.0. There the fix is a mixin for the classes that GPy derives from `paramz` (`UpdatesOffMixin` in `GPy/core/parameterization/param.py`), with the same tests, so it does not need a new `paramz` release.

## Progress Updates

### 2027-01-01

Fixed, with tests in `GPy/testing/test_update_model.py`.
