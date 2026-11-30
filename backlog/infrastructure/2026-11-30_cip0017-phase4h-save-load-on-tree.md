---
id: 2026-11-30_cip0017-phase4h-save-load-on-tree
title: "CIP-0017 Phase 4h: save, load and HDF5 round trips on the tree"
status: Completed
priority: Medium
created: "2026-11-30"
last_updated: "2026-11-30"
category: infrastructure
related_cips:
- "0017"
owner: Neil Lawrence
dependencies:
- 2026-11-30_cip0017-phase4f-base-classes-off-paramz
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4h: save, load and HDF5 on the tree

## Description

Several public entry points touch paramz serialisation and have not been checked
against the tree:

- `GPy.load` (through `paramz_load` in `GPy/core/parameterization/__init__.py`)
- `Parameterized.save(filename, ftype='HDF5')`
- `GP.save_model` and `GP.load_model`, `Model.to_dict`
- `Pickleable.pickle`

Make each of these work on the tree without paramz, and keep 1.16 and 1.20 saved
models loading (CIP-0017 open question 4, compatibility unpickler).

## Acceptance Criteria

- [x] HDF5 save then load reproduces `param_array` for exact and sparse models (note: `Parameterized.save(..., ftype='HDF5')` is a raw parameter-array stub that never saved constraints, priors or ties; recommend a `FutureWarning` in Phase 5a pointing users to `save_model` / `to_dict`)
- [x] `GP.save_model` / `load_model` round-trip for exact (with ties) and sparse models
- [x] Pickle fixtures from 1.16 and 1.20 load (checked in under `GPy/testing/fixtures/cip0017_*.pickle`) via GPy's compatibility unpickler in `GPy/core/parameterization/pickleable.py`
- [x] `Model.to_dict` output recorded and asserted for a representative model set (`GPRegression`, `SparseGPRegression`, `GPClassification`)

## Implementation Notes

- Phase 4f removes the paramz bases first, so the tree must be the serialised state.
- Record in the CIP whether the HDF5 path needs a `FutureWarning` in Phase 5a.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md) (Phase 4 status, 2026-11-30)

## Progress Updates

### 2026-11-30

Created when Phase 4 was reopened. Coverage was not verified before this.

Completed on branch `cip0017-phase4f-base-classes`:
- Added `_CompatUnpickler` and `load()` to `GPy/core/parameterization/pickleable.py`, remapping historical `paramz.*` and `GPy.core.parameterization._paramz.*` module paths to `GPy.core.parameterization.*`.
- Switched `GPy.load` (`GPy/__init__.py`) to use `GPy.core.parameterization.pickleable.load` instead of `paramz_load`.
- Fixed a bug in `Model._checkgrad` where calling `m.checkgrad()` on a tied model indexed `dx` with the untied length instead of `len(optimizer_array)`.
- Checked in 1.16-compat and 1.20 pickle fixtures (`GPy/testing/fixtures/cip0017_*.pickle`) and added `GPy/testing/test_cip0017_phase4h_save_load.py` covering `GPy.load`, fixtures, `save_model`/`load_model`, `to_dict`, and `Parameterized.save(..., ftype='HDF5')`.
- Recorded in CIP-0017 that `Parameterized.save(..., ftype='HDF5')` is a raw parameter-array stub and should receive a `FutureWarning` in Phase 5a pointing to `save_model` / `to_dict`.
