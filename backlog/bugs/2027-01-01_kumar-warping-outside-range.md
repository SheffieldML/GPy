---
id: "2027-01-01_kumar-warping-outside-range"
title: "KumarWarping gives wrong predictions outside the range of the data, without a warning"
status: "Proposed"
priority: "Medium"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "bugs"
related_cips: []
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- input-warping
- prediction
---

# Task: KumarWarping gives wrong predictions outside the range of the data, without a warning

## Description

Found while reviewing #1474. The fault is on `main` and is separate from that change.

`KumarWarping` scales each input with `Xmin` and `Xmax`, and then computes `1 - (1 - x^a)^b`, which is only defined for a scaled input in [0, 1]. By default `Xmin` and `Xmax` are the range of the training inputs, so any test input outside the data is outside the domain of the warping. `InputWarpedGP` does not report this. What happens depends on the parameters.

For `Y = log(X + 0.1)`, with 25 inputs from 0 to 10, `RBF(1, lengthscale=0.3)` and a noise variance of 0.001, the prediction at `x = 12` (true value 2.49) is:

| `a`, `b` | Warped input | Mean | Variance |
|---|---|---|---|
| 1, 1 | 1.20 | 1.86 | 0.077 |
| 0.5, 1.8 | NaN | 0.00 | 1.001 |
| 2, 2 | 0.81 | 1.99 | 0.0013 |

- **NaN:** a negative number is raised to a fractional power. `stationary_ops.scaled_dist` replaces a NaN distance with its largest distance, so the covariance with the data is zero and the prediction is the prior. The mean and the variance jump at the edge of the data.
- **Folding:** for other parameters, such as `a = b = 2`, the warping is not monotonic outside [0, 1]. A point outside the data is given the prediction of a point inside it, with a small variance. Nothing in the result shows that it is wrong.

The example in #641 ("Input warped GP gives nan prediction") has three of its ten test inputs outside the training range. It was closed in favour of #1211. It now returns the prior instead of NaN, so the fault is harder to see.

The default limits of `plot` extend 25% beyond the data, so the jump will show in default 1D plots once `plot` works for this model (see #1474).

## Acceptance Criteria

- [ ] Predicting with an input outside `[Xmin, Xmax]` in a warped dimension gives a warning that names `Xmin` and `Xmax`
- [ ] No warning for inputs inside the range, or for dimensions that are not in `warping_indices`
- [ ] The prediction outside the range is defined and documented, and does not depend on a NaN reaching the kernel
- [ ] An input outside the range is never given the prediction of a different point inside it with no warning
- [ ] The docstrings of `InputWarpedGP` and `KumarWarping` say that `Xmin` and `Xmax` should cover the inputs at which the model will predict
- [ ] Tests cover the NaN and folding cases, below and above the range
- [ ] `CHANGELOG.md` records the change in behaviour

## Implementation Notes

Passing `Xmin` and `Xmax` that cover the prediction inputs already avoids the problem. With `Xmin = -5` and `Xmax = 15`, the second row of the table gives a mean of 2.34 and a variance of 0.0015.

To decide: what to return outside the range, as well as the warning.

- **The prior:** the present result in the NaN case. It does not claim to know anything, but it jumps at the edge.
- **Clamp to the edge:** continuous, but the variance stays small however far the input is from the data.
- **Raise an error:** the clearest, but it breaks existing code, and default plots.

The check belongs in `KumarWarping.f` when `test_data=True`, where the scaled inputs are computed. The NaN guard in `stationary_ops` is there for other reasons and should not change.

Check whether `release/1.16` needs the same change.

## Related

- PR: #1474
- Issues: #641, #1211

## Progress Updates

### 2027-01-01

Task created. The figures above, and the #641 example, were reproduced on `main` at `2779060d`.
