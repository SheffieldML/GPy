---
id: 2026-11-30_cip0017-phase5a-deprecate-paramz-names
title: "CIP-0017 Phase 5a (1.20): FutureWarning on paramz-facing public names"
status: Completed
priority: Medium
created: "2026-11-30"
last_updated: "2026-11-30"
category: infrastructure
related_cips:
- "0017"
- "0010"
owner: Neil Lawrence
dependencies:
- 2026-11-30_cip0017-phase4f-base-classes-off-paramz
- 2026-11-28_cip0010-deprecation-helper
tags:
- backlog
- cip0017
- paramz
- deprecation
---

# Task: CIP-0017 Phase 5a (1.20): deprecate paramz-facing public names

## Description

CIP-0010 says nothing user-facing is removed during 1.x. Deprecated features keep
working and warn with `FutureWarning` for at least one minor release (REQ-0003).
Phase 5a adds those warnings on 1.20 and changes no behaviour. Removal is Phase 5b
in GPy2.

Each entry below gets a row in `GPy/util/deprecation.py` (`REGISTRY`) and in
`DEPRECATIONS.md`:

- `GPy.Param`, `GPy.core.parameterization.param.Param`
- `GPy.Parameterized`, `GPy.core.parameterization.parameterized.Parameterized`
- `GPy.ObsAr`
- `Pickleable` (through `GPy.core.Parameterized.pickle`)
- `paramz_load` (through `GPy.load`), only when it is called directly
Transformations are not on this list. They are core API used by the optimiser,
the parameter tree and GPy's own likelihoods and models (CIP-0017, Transformations
decision, 2026-11-30). They are owned by GPy after 4f and keep their names in GPy2.

Use replacement text where one exists, otherwise "not carried into GPy2".

## Acceptance Criteria

- [x] Each entry in the list above emits one `FutureWarning` on user access
- [x] No warning on GPy's own internal use (test by running the full suite with warnings as errors for these keys, filtered to user call sites)
- [x] `DEPRECATIONS.md` and `REGISTRY` agree (`test_deprecation_helper` green)
- [x] Full suite green

## Implementation Notes

- Run after 4f so the warnings attach to the final class identities.
- `test_deprecation_helper` must include a check that no transformation name is
  registered as deprecated.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md) (Phase 5a)
- CIP: [CIP-0010](../../cip/cip0010.md) (deprecation contract)
- REQ-0003 (deprecations visible before successor)

## Progress Updates

### 2026-11-30

Created when Phase 5 was split into 5a (now, 1.20) and 5b (GPy2).

Completed on branch `cip0017-phase5a-deprecations`:
- Registered six Phase 5a entries in `GPy/util/deprecation.py` and regenerated `DEPRECATIONS.md`: `param-class` (`GPy.Param`), `parameterized-class` (`GPy.Parameterized`), `obsar-class` (`GPy.ObsAr`), `pickleable-pickle` (`Pickleable.pickle` -> `Model.save_model`), `paramz-load` (`GPy.core.parameterization.paramz_load` -> `GPy.load`), and `parameterized-save-hdf5` (`Parameterized.save` -> `Model.save_model`, per Phase 4h).
- Added `warn_deprecated_if_external` so GPy's own internal use emits zero `FutureWarning`s while user call sites (including direct instantiation and user `Parameterized` subclasses) emit one `FutureWarning`.
- Added triggers, transformation non-deprecation guard, internal zero-warning check, and user subclass test in `GPy/testing/test_deprecation_helper.py`.
- Verified `scripts/api_inventory.py --check`, refreshed `PARAMZ_INVENTORY.txt`, and ran the full suite with `-W 'error::FutureWarning:GPy\.(?!testing\.)'` (1206 passed, 11 skipped, 0 failed).
