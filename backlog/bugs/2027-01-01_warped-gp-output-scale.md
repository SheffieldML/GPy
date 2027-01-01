---
id: "2027-01-01_warped-gp-output-scale"
title: "WarpedGP returns outputs on the wrong scale"
status: "Completed"
priority: "High"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "bugs"
related_cips: []
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- models
- warped-gp
- normalizer
---

# Task: WarpedGP returns outputs on the wrong scale

## Description

Reported and fixed by an outside contributor in #1452.

- `posterior_samples` was inherited from `GP`, which does not know about the warping, so it returned latent values where `predict` returns values on the scale of `Y`. Plots of samples were wrong too. This happened with the default arguments.
- With `normalizer=True` the warping is fitted to the standardized `Y`, but `predict` and `predict_quantiles` undid the standardization before the inverse warping, and `log_predictive_density` did not standardize `y_test`.

In an example with true values of about 732 and 682, the samples had means of 4.9 and 4.6, and `predict` with a normalizer gave 2342 and 2282.

## Acceptance Criteria

- [x] `posterior_samples` has the mean, variance and quantiles that `predict` and `predict_quantiles` give
- [x] With a normalizer, the outputs equal those of a model of the standardized `Y`, mapped back to the scale of `Y`
- [x] `log_predictive_density` integrates to one over `y`, with and without a normalizer
- [x] `CHANGELOG.md` records the change in behaviour
- [x] #1452 is merged to `main`

## Implementation Notes

With `predict_in_warped_space = False`, `predict`, `predict_quantiles` and `posterior_samples` return the latent values, without the scale of the normalizer. Without a normalizer these are the same as before. The plots show the data on that scale.

The changelog line is on the branch of 2027-01-01_warped-gp-new-data, which follows #1452.

## Progress Updates

### 2027-01-01

Reviewed #1452. Both of its tests fail on the old code, and the full test suite passes. Merged.
