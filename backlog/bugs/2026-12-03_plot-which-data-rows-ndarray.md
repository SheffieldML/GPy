---
id: "2026-12-03_plot-which-data-rows-ndarray"
title: "get_which_data_rows/ycols crash when which is an ndarray (compare to \"all\")"
status: "Completed"
priority: "High"
created: "2026-12-03"
last_updated: "2026-12-03"
category: "bugs"
related_cips: ["0013"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- plotting
- ndarray
- release-1.16
- cherry-pick
---

# Task: Fix `which_data_rows` / `which_data_ycols` ndarray compare crash

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

`get_which_data_rows` and `get_which_data_ycols` in `GPy/plotting/gpy_plot/plot_util.py` tested `which == "all"` before checking the argument type. When `which` is a NumPy `ndarray` (index array or boolean mask), that comparison is elementwise and cannot be used as a boolean, so plotting raised:

```text
ValueError: The truth value of an array with more than one element is ambiguous.
```

This broke Hierarchical (and any) `m.plot(which_data_rows=mask_or_indices)` calls, including notebook cells that pass `np.flatnonzero(...)`.

### Reproduction

```python
import numpy as np
from GPy.plotting.gpy_plot.plot_util import get_which_data_rows

class _Dummy:
    output_dim = 3

get_which_data_rows(_Dummy(), np.array([0, 2, 4]))
# ValueError: The truth value of an array with more than one element is ambiguous.
```

## Acceptance Criteria

- [x] `get_which_data_rows` / `get_which_data_ycols` accept `None`, `"all"`, and `ndarray` selectors without a truth-value error.
- [x] Unit tests cover None / `"all"` / ndarray (index and mask) selectors (`GPy/testing/test_plot_which_data_rows.py`).
- [x] Fix merged to `main` ([#1385](https://github.com/SheffieldML/GPy/pull/1385)).
- [ ] Cherry-pick onto `release/1.16` for the 1.16.x line (CIP-0013 bugfix backport) — PR [#1386](https://github.com/SheffieldML/GPy/pull/1386) open.

## Implementation Notes

Guard the `"all"` / `None` branch with an explicit type check (or identity compare) before any array-valued comparison, then return the ndarray selector unchanged.

Cherry-pick commits from `main`:

- `556c0868` — Fix which_data_rows/ycols string compare breaking on ndarrays
- `0c1703dd` — Format which_data_rows helpers to satisfy ruff format

## Related

- CIP: 0013 (release ladder; bugfix backports to `release/1.16`)
- PRs: [#1385](https://github.com/SheffieldML/GPy/pull/1385) (`main`); [#1386](https://github.com/SheffieldML/GPy/pull/1386) (`release/1.16` backport)

## Progress Updates

### 2026-12-03

Task created retrospectively after #1385 merged to `main`. Fix and tests are on `main`; 1.16 cherry-pick still open.

### 2026-12-03 (backport)

Cherry-picked `556c0868` and `0c1703dd` onto `backport/1.16-plot-which-data-rows` from `release/1.16`. Opened [#1386](https://github.com/SheffieldML/GPy/pull/1386). Local `test_plot_which_data_rows` (3 tests) passed. Acceptance criterion remains open until #1386 merges.
