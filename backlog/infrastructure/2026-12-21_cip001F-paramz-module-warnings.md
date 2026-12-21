---
id: "2026-12-21_cip001F-paramz-module-warnings"
title: "CIP-001F — FutureWarning on user access to the vendored paramz module paths"
status: "Ready"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-21"
category: "infrastructure"
related_cips: ["001F", "0017", "0010"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- deprecation
- paramz
- release-1.20
---

# Task: FutureWarning on user access to the vendored paramz module paths

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

`_paramz_bootstrap.install_paramz_aliases` registers the vendored copy as
`sys.modules["paramz"]` and its submodules. CIP-0017 Phase 5a warns when users
construct `Param`, `Parameterized` or `ObsAr`, call `m.pickle` or
`paramz_load`. A check on 2026-12-21 found these paths silent:

- `import paramz`, `import paramz.transformations`, `paramz.caching.Cache_this`
- `paramz.load(f)`
- subclassing `paramz.Model` directly
- `import GPy.core.parameterization._paramz`
- `pickle.load` of an old pickle whose class paths are `paramz.*`

None of these names exists in GPy2, so 1.20 must warn (REQ-0003). This is an
rc1 blocker.

## Acceptance Criteria

- [ ] New registry entry `paramz-module` in `GPy/util/deprecation.py` and a matching `DEPRECATIONS.md` row (GPy2 status "not carried"; message points at `GPy.load` / `Model.save_model` and the `GPy.core.parameterization` façade)
- [ ] Attribute access on `paramz` and each aliased submodule from a frame outside the `GPy` package emits one `FutureWarning`
- [ ] User `pickle.load` of a `paramz.*`-path pickle warns (decided at CIP-001F Accept)
- [ ] Silent: `import GPy`, ordinary model use (`GPRegression`, optimise, constrain), `GPy.load` of the same pickle, GPy's internal imports
- [ ] One test per silent path listed above, plus the silent cases
- [ ] Full suite green; `test_deprecation_helper` agrees with `DEPRECATIONS.md`

## Implementation Notes

- Wrap the vendor in a `types.ModuleType` subclass whose `__getattr__` /
  `__getattribute__` checks the caller with the same outside-GPy rule as
  Phase 5a, then delegates. Register the wrapper, not the vendor, in
  `sys.modules`.
- Pickle resolves classes through `getattr` on the module from C, so the
  first Python frame is the user's caller. `GPy.load` is inside GPy and stays
  silent.
- Watch identity: `paramz.X is GPy.core.parameterization.X` must still hold
  (tests in `test_cip0017_phase4f_*`).
- Probe scripts used for the gap check: see CIP-001F "Deprecation coverage".

## Related

- CIP: 001F, 0017 (Phase 5a), 0010
- Code: `GPy/core/parameterization/_paramz_bootstrap.py`, `GPy/util/deprecation.py`

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.
