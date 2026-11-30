---
id: 2026-11-30_cip0017-phase4g-index-operations
title: "CIP-0017 Phase 4g: index operations off paramz for GP, HeteroscedasticGaussian and SSGPLVM"
status: Ready
priority: Medium
created: "2026-11-30"
last_updated: "2026-11-30"
category: infrastructure
related_cips:
- "0017"
owner: Neil Lawrence
dependencies:
- 2026-11-29_cip0017-phase4e-model-ties-and-jax-check
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4g: index operations off paramz

## Description

`_parent_index_` and `_raveled_index` are paramz internals. They are used by
`GPy.core.GP`, `GPy.likelihoods.Gaussian` (`HeteroscedasticGaussian`) and
`GPy.models.SSGPLVM`. The API inventory excludes underscore names, so these are
not public, but the public classes depend on them. Phase 0 recorded this as open
question 5.

Replace these uses with the tree's own index (the tree already knows each leaf's
position in the flat vector). Keep the public subset of the facade unchanged.

## Acceptance Criteria

- [ ] `GP`, `HeteroscedasticGaussian` and `SSGPLVM` no longer reference `_parent_index_` or `_raveled_index`
- [ ] `scripts/api_inventory.py --check` stays green
- [ ] Heteroscedastic and SSGPLVM test suites pass unchanged
- [ ] `PARAMZ_INVENTORY.txt` regenerated and the counts reviewed

## Implementation Notes

- Open question 5 in CIP-0017 needs a recorded answer for the underscore names,
  which the inventory cannot decide.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md) (Phase 4 status, 2026-11-30)

## Progress Updates

### 2026-11-30

Created when Phase 4 was reopened.
