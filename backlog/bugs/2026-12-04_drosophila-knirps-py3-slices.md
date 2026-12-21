---
id: "2026-12-04_drosophila-knirps-py3-slices"
title: "drosophila_knirps uses Python 2 float division and pandas Series[:, None]"
status: "Completed"
priority: "High"
created: "2026-12-04"
last_updated: "2026-12-21"
category: "bugs"
related_cips: ["001F"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- datasets
- python3
- pandas
- drosophila
---

# Task: Fix `drosophila_knirps` for Python 3 / modern pandas

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

`GPy.util.datasets.drosophila_knirps` still has two Python-2-era failures on current stacks:

1. **Float slice bounds** — `inx[leng * 2 / 2 : leng * 2] = 1` uses `/`, so the start index is a float and raises:

   ```text
   TypeError: slice indices must be integers or None or have an __index__ method
   ```

2. **Pandas indexing** — `df["t"][:, None]` (and the same for `x` / `expression1` / `expression2`) fails on modern pandas; Series no longer support that ND indexing.

`pods.datasets.drosophila_knirps` already has the fixed pattern (`.to_numpy()[:, np.newaxis]` and `leng * 2 // 2`). Align GPy’s copy with pods.

Surfaced while checking `compbio/SpatioTemporalGeneProteinDrosophila.ipynb` on SheffieldML/notebook (that notebook now loads via pods; plot cells there use `leng // 2` on the stacked `X`).

### Reproduction

```python
import numpy as np

leng = 10
inx = np.zeros(leng * 2)[:, None]
inx[leng * 2 / 2 : leng * 2] = 1  # TypeError on Python 3
```

## Acceptance Criteria

- [ ] `drosophila_knirps` builds `X` / `Y` without float-slice or pandas Series ND-index errors.
- [ ] Column extraction uses `.to_numpy()` (or equivalent) before `[:, None]` / `newaxis`.
- [ ] Output-index assignment uses integer division (`//`) or an equivalent integer half split (`leng:2 * leng`).
- [ ] Behaviour matches pods: first half of rows index `0` (mRNA), second half index `1` (protein).
- [ ] Small unit/smoke test or dataset test covers the helper (no network if data already cached / mocked).

## Implementation Notes

Minimal edit in `GPy/util/datasets.py` inside `drosophila_knirps`:

```python
t = df["t"].to_numpy()[:, np.newaxis]
x = df["x"].to_numpy()[:, np.newaxis]
g = df["expression1"].to_numpy()[:, np.newaxis]
p = df["expression2"].to_numpy()[:, np.newaxis]
...
inx[leng : leng * 2] = 1  # or leng * 2 // 2 : leng * 2
```

Prefer matching pods verbatim where practical so the two loaders do not drift again.

## Related

- pods: `pods.datasets.drosophila_knirps` (already fixed)
- Notebook: SheffieldML/notebook `compbio/SpatioTemporalGeneProteinDrosophila.ipynb` (plot `which_data_rows` slices fixed separately)
- Nearby plot bug: `2026-12-03_plot-which-data-rows-ndarray` (different failure mode)

## Progress Updates

### 2026-12-04

Task created after confirming GPy `main` still has `/` slice and `df[col][:, None]` in `drosophila_knirps`; notebook on SheffieldML/notebook `main` already uses pods for data load.

### 2026-12-21
Fixed under CIP-001F: columns are taken with `.to_numpy()[:, None]` and the protein half of the indicator is `inx[leng : leng * 2] = 1`, matching `pods.datasets.drosophila_knirps`. Regression test with a synthetic CSV (no network) in `GPy/testing/test_cip001F_bug_fixes.py`.
