---
id: "2027-01-01_hierarchical-changes-cached-covariance"
title: "Hierarchical changes the cached covariance of its first kernel"
status: "Completed"
priority: "High"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "bugs"
related_cips: ["0018"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernel
- caching
- gradients
---

# Task: Hierarchical changes the cached covariance of its first kernel

## Description

Found while checking the kernels of CIP-0018 Phase 4.

- `Hierarchical.K` added the covariance of each group in place, to the array that its first kernel had cached. A second call with the same inputs then added them again, and the gradients of the first kernel, which use the cached covariance, were wrong. A `GPRegression` with two `RBF` levels failed `checkgrad`, so optimisation followed a wrong gradient. The likelihood itself was right for sorted data.
- Only the blocks within each run of equal indices were added. If the rows of a group were not next to each other, the covariance between the runs was left out. Shuffling the rows of an example changed the log-likelihood from -16.24 to -23.66.
- There was no test of `Hierarchical`: the two tests with that name use `IndependentOutputs`.

## Acceptance Criteria

- [x] `K` gives the same values each time it is called
- [x] The gradient of a model agrees with finite differences
- [x] The likelihood does not depend on the order of the rows
- [x] `CHANGELOG.md` records the change in behaviour
- [x] Merged to `main`

## Implementation Notes

`K` starts from a copy, and uses all the rows of a group (`index_to_groups`). The same change corrects `IndependentOutputs.gradients_X`, which used the wrong kernels of a list if an index was not in the data.

## Progress Updates

### 2027-01-01

Fixed, with tests in `GPy/testing/test_cip0018_phase4_gradients.py`. Merged to `main` in #1457. The fix for 1.16 was merged in #1458 and released in GPy 1.16.2.
