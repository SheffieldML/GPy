---
id: 2026-11-30_cip0017-phase5a-deprecate-paramz-names
title: "CIP-0017 Phase 5a (1.20): FutureWarning on paramz-facing public names"
status: Ready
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
- public transformations (`Logexp`, `Logistic`, `Exponent`, `NegativeExponent`,
  `NegativeLogexp`, `Square`, `Transformation`), if CIP-0017 decides they are
  user-facing rather than internal

Use replacement text where one exists, otherwise "not carried into GPy2".

## Acceptance Criteria

- [ ] Each entry in the list above emits one `FutureWarning` on user access
- [ ] No warning on GPy's own internal use (test by running the full suite with warnings as errors for these keys, filtered to user call sites)
- [ ] `DEPRECATIONS.md` and `REGISTRY` agree (`test_deprecation_helper` green)
- [ ] Full suite green

## Implementation Notes

- Decide the transformations question before implementing (listed as open in the
  description above).
- Run after 4f so the warnings attach to the final class identities.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md) (Phase 5a)
- CIP: [CIP-0010](../../cip/cip0010.md) (deprecation contract)
- REQ-0003 (deprecations visible before successor)

## Progress Updates

### 2026-11-30

Created when Phase 5 was split into 5a (now, 1.20) and 5b (GPy2).
