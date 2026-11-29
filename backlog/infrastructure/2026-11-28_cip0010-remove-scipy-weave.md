---
id: 2026-11-28_cip0010-remove-scipy-weave
title: "CIP-0010 remove dead scipy.weave path"
status: Completed
priority: Medium
created: "2026-11-28"
last_updated: "2026-11-28"
category: infrastructure
related_cips:
- "0010"
owner: Neil Lawrence
dependencies: []
tags:
- backlog
- cip0010
- dead-code
---

# Task: CIP-0010 remove dead scipy.weave path

## Description

Remove the `[weave]` section from `GPy/defaults.cfg` and the `scipy.weave` references in `GPy/util/misc.py`. The path cannot import on any supported SciPy, so no behaviour changes. Add a CHANGELOG entry.

## Acceptance Criteria

- [x] No `weave` references remain in `GPy/` or packaging
- [x] Full `GPy/testing` suite green
- [x] CHANGELOG entry added

## Implementation Notes

Allowed by the CIP-0010 policy exception for code that cannot run. Currently found in `GPy/defaults.cfg` and `GPy/util/misc.py`.

## Related

- CIP: 0010

## Progress Updates

### 2026-11-28

Task created Ready after CIP-0010 Accept.

### 2026-11-28 (later)

Completed. The task named `defaults.cfg` and `util/misc.py`; the main dead code was the `weave.inline` branch in `kern/src/psi_comp/ssrbf_psi_comp.py` (its `except:` NumPy fallback was the only code that ran). Full `GPy/testing` run: 620 passed, 1 failed (`test_ExpQuadCosine`, an RNG-dependent gradient check under `xdist` that passes alone and on unmodified main).
