---
id: "2026-11-29_set-prior-overwrites-transform"
title: "Priorizable.set_prior unconditionally overwrites existing compatible parameter transforms"
status: "Completed"
priority: "Medium"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "bugs"
related_cips: ["0015"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- parameterization
- priors
- transforms
---

# Task: `set_prior` overwrites compatible transforms (e.g. `Exponent` → `Logexp`)

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).

## Description

`Priorizable.set_prior` in `GPy/core/parameterization/priorizable.py` unconditionally calls `self.constrain_positive(warning)` when `prior.domain is _POSITIVE` (and `self.constrain_negative(warning)` when `prior.domain is _NEGATIVE`):

```python
if prior.domain is _POSITIVE:
    self.constrain_positive(warning)
elif prior.domain is _NEGATIVE:
    self.constrain_negative(warning)
```

`constrain_positive` replaces whatever constraint is currently on the parameter with the default `Logexp` (softplus) transform, even if the parameter already has a `_POSITIVE`-domain transform such as `Exponent`. When `warning=False` is passed, this replacement happens silently.

Because `log_prior()` includes the transform's log-Jacobian, silently switching from `Exponent` to `Logexp` changes the unconstrained posterior density `log p(u | y)`, its mode, its Hessian, and any Laplace/INLA/HMC integration performed in unconstrained space `u`.

Found while cross-checking GPc's `CInlaHyperparameters` (GPc CIP-0044) against GPy's `INLAHyperparameters` (GPy CIP-0015): setting `Exponent()` and then calling `set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)` silently reverted both kernel parameters to `Logexp`, shifting the fitted mode lengthscale from `0.834` to `0.734`.

### Reproduction

```python
import numpy as np
import GPy
from GPy.core.parameterization.transformations import Exponent

k = GPy.kern.RBF(1)
k.lengthscale.unconstrain()
k.lengthscale.constrain(Exponent())
assert str(k.lengthscale.constraints) == "{Exponent: array([0])}"

k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
# Expected: Exponent preserved (domain is already _POSITIVE)
# Actual:   {Logexp: array([0])}
print(k.lengthscale.constraints)
```

## Acceptance Criteria

- [x] When `prior.domain` is `_POSITIVE` (or `_NEGATIVE`) and all elements of the parameter already have a constraint whose `domain` matches `prior.domain` (excluding `__fixed__` if appropriate), `set_prior` preserves the existing transform instead of overwriting it with `Logexp` / `NegativeLogexp`.
- [x] When the parameter is unconstrained or has a constraint with an incompatible domain, `set_prior` continues to apply `constrain_positive` / `constrain_negative` (with `warning` behaviour preserved).
- [x] Unit tests in `GPy/testing` cover `Exponent` + positive prior (both orders) and verify the existing transform is kept and `optimizer_array` maps through `exp`.
- [x] Existing parameterization, prior, and INLA tests pass.

## Implementation Notes

- In `GPy/core/parameterization/priorizable.py`, `set_prior` already inspects `self.constraints.properties_for(rav_i)` for the `_REAL` branch; the `_POSITIVE` and `_NEGATIVE` branches can check whether the existing constraints already satisfy `c.domain is prior.domain` before calling `constrain_positive` / `constrain_negative`.
- Check how `__fixed__` elements interact with `set_prior` so fixed parameters are not unexpectedly unfixed or rejected.

## Related

- CIP: 0015 (INLA hyperparameter integration, where the Jacobian in `u`-space makes the transform choice visible)
- GPc CIP-0044: `cip/cip0044/gpy_reference.py` (workaround: call `set_prior` before `constrain(Exponent())` and assert `exp(u)` on the built model)

## Progress Updates

### 2026-11-29

Task created with Proposed status after discovering the silent `Exponent` → `Logexp` reset during the GPc CIP-0044 vs GPy CIP-0015 benchmark comparison.

### 2026-11-29 (fixed)

Fixed in CIP-0017 Phase 3. `set_prior` now keeps a compatible transform (all unfixed elements carry exactly one transform whose domain matches the prior's). Otherwise it calls `constrain_positive` / `constrain_negative` as before. Tests: `GPy/testing/test_cip0017_priors_constraints.py`. Six of the new bug tests fail on the previous `priorizable.py`.

The fall-through path (no compatible transform) still applies the default, but now keeps fixed entries fixed with their values. Previously `constrain_positive` unfixed them and `initialize` rewrote their values. Decided by Neil (2026-11-29). Tests: `test_fixed_entry_stays_fixed_when_*`.
