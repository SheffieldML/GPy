---
id: "2027-01-01_cip001F-sparse-lq-speed"
title: "CIP-001F — sparse models are slower than 1.16.1 under the LQ default"
status: "In Progress"
priority: "High"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "infrastructure"
related_cips: ["001F", "0013"]
owner: "Neil Lawrence"
dependencies: ["2026-12-21_cip001F-lq-default"]
tags:
- backlog
- performance
- sparse
- lq
- release-1.20
---

# Task: Sparse models are slower than 1.16.1 under the LQ default

## Description

The model-level comparison with 1.16.1 (CIP-001F, GPy #1471) finds sparse models
1.16 to 1.31 times slower on Linux and 1.34 to 1.53 times on macOS. With
`sparse_linalg="stable"` on macOS they are within 1.07.

The cause is in the LQ step. It takes a full QR of `[I, F].T`, forms the
orthogonal factor explicitly, and discards it: inference uses only `L`.

## Acceptance Criteria

- [x] `lq` no longer forms the orthogonal factor when only `L` is needed
- [x] `L` is as accurate as the Householder factor, checked against high-precision values, including badly conditioned cases
- [x] The `numerical_stability/` suite passes unchanged
- [x] Sparse models within the proposed limit of 1.10 of 1.16.1 on macOS
- [ ] The same on Linux, in the `models` job of the performance gate (DTCVAR passes; FITC is at the limit)

## Implementation Notes

`sparse_linalg.lq_identity_factor` computes `L` alone. With NumPy it uses:

- **CholeskyQR2** when it is provably as stable as Householder QR (Yamamoto et al.,
  ETNA 44, 2015). The smallest singular value of `[I, F]` is at least 1, so the trace
  of `I + F F.T` bounds its condition number and the check costs nothing.
- **Householder QR** (`dtpqrt`, using the triangular top block) otherwise.

Other backends, such as JAX, keep the QR they had. `lq_factor`, and
`factor_I_plus_AA` by default, still return `Q`.

Separately, `stationary_ops._safe_sqrt` takes the square root directly with NumPy.
The result has the same bits. The guard it skips is only for differentiation under JAX.

### Accuracy

Largest error in a row of `L`, relative to the row, against 60-digit arithmetic
(M=40, N=300, smooth kernel):

| 1 / noise | New | Householder | `stable` |
|---|---|---|---|
| 1e4 | 5e-15 | 3e-15 | 1e-11 |
| 1e7 | 2e-13 | 1e-13 | 4e-9 |
| 1e12 (fallback) | 2e-11 | 3e-11 | 7e-4 |

### Speed

Time relative to 1.16.1, macOS (Accelerate), one thread:

| Models | Before | After |
|---|---|---|
| gp-scuderia `timing_sparse` (8 timings, M=32) | 1.34 to 1.53 | 1.01 to 1.04 |
| N=2000, M=100, noise 0.1 | 1.62 | 1.05 |
| N=4000, M=200, noise 0.1 | 1.40 | 1.02 |
| N=4000, M=32, noise 1e-8 | 1.51 | 1.47 |
| N=2000, M=100, noise 1e-8 | 1.72 | 1.41 |

Linux, one thread, the performance gate's `models` job. Before is the run on #1471,
after is run 53165601735:

| Models | Before | After |
|---|---|---|
| All 8 sparse timings | 1.16 to 1.31 | 1.02 to 1.12 |
| DTCVAR (4) | | 1.02 to 1.06 |
| FITC (4) | | 1.06 to 1.12: two over the limit, one inconclusive |

The last two rows of the macOS table use the fallback. It starts at a noise variance of roughly 1e-5 times
the signal variance at these sizes. That is where `stable` loses accuracy, so the
extra time buys something.

## Related

- CIP: 001F, 0013

## Progress Updates

### 2027-01-01

Cause found and fix written on `cip001F-sparse-speed`. The GPLVM timings that are
also over the limit have a different cause, outside GPy: one optimiser step takes the
same time as in 1.16.1 (ratio 1.007). gp-scuderia changes the noise variance while
updates are on. 1.16.1 then left the other gradients stale (fixed by #1445), so it
skipped work that this release does. With the noise given to the constructor instead,
the GPLVM timings are 1.00 to 1.02 times 1.16.1 on macOS. That change is for gp-scuderia.

Tests: `test_fitc_lq_matches_stable_ll` and `test_vardtc_lq_matches_stable_ll`
compared a cached likelihood with itself, because assigning `inference_method` does
not recompute the model. They now recompute, and the FITC test checks gradients too.
