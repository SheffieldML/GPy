---
id: 2026-11-30_cip0017-phase4h-save-load-on-tree
title: "CIP-0017 Phase 4h: save, load and HDF5 round trips on the tree"
status: Ready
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

- [ ] HDF5 save then load reproduces parameters, constraints, priors and ties for exact and sparse models
- [ ] `GP.save_model` / `load_model` round-trip for exact and sparse models
- [ ] Pickle fixtures from 1.16 and 1.20 load (checked in as fixtures)
- [ ] `Model.to_dict` output recorded for a representative model set

## Implementation Notes

- Phase 4f removes the paramz bases first, so the tree must be the serialised state.
- Record in the CIP whether the HDF5 path needs a `FutureWarning` in Phase 5a.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md) (Phase 4 status, 2026-11-30)

## Progress Updates

### 2026-11-30

Created when Phase 4 was reopened. Coverage was not verified before this.
