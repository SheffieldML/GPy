---
id: "2027-01-01_warped-gp-new-data"
title: "WarpedGP gives wrong results after set_XY, and lacks the warping in other methods"
status: "In Progress"
priority: "High"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "bugs"
related_cips: []
owner: "Neil Lawrence"
dependencies: ["2027-01-01_warped-gp-output-scale"]
tags:
- backlog
- models
- warped-gp
- data-loss
---

# Task: WarpedGP gives wrong results after set_XY, and lacks the warping in other methods

## Description

Found while reviewing #1452. None of these is caused by that change.

- `set_XY`, `set_X` and `set_Y` applied the warping twice, with no error. Setting the same data again changed a prediction from 743 to 4.9.
- Without a normalizer, they also wrote the warped values into the array that the caller gave as `Y`.
- They raised a `ValueError` for a different number of points.
- `predict_noiseless` raised an `AttributeError`.
- `log_predictive_density_sampling` ignored the warping, so its values had no meaning.
- `posterior_samples_f` returned latent values, and with a normalizer these were rescaled as if they were `Y`.

## Acceptance Criteria

- [x] A model with new data equals a new model of that data, for the same and for a different number of points
- [x] The arrays given to `set_XY` do not change
- [x] `predict_noiseless` agrees with the exact moments for a log warping
- [x] `log_predictive_density_sampling` agrees with `log_predictive_density`
- [x] `posterior_samples_f` has the moments that `predict_noiseless` gives
- [x] Models pickled before the change still load
- [ ] Merged to `main`, after #1452

## Implementation Notes

- `parameters_changed` wrote the warped data into `Y_normalized` in place. After `set_XY` without a normalizer, that is the same array as `Y`, and `set_XY` then took the warped values as the new data. `parameters_changed` now makes a new array, and `Y_untransformed` is a property computed from `Y` and the normalizer, so it cannot be out of date.
- `predict_noiseless` raises `NotImplementedError` for `full_cov=True`. The covariance between points is not available after the inverse warping.
- Not changed: `predictive_gradients` still returns the gradients of the latent function, not of `Y`.

## Progress Updates

### 2027-01-01

Fixed, with tests in `GPy/testing/test_warped_gp.py`.
