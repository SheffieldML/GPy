# Discussion draft for CIP-000E

Post as an **Ideas** discussion on https://github.com/SheffieldML/GPy/discussions
(same pattern as [#1268](https://github.com/SheffieldML/GPy/discussions/1268)).

After posting, set the CIP Summary link to the Discussion URL.

`gh` on this machine currently reports an invalid keyring token
(`gh auth login -h github.com` to refresh), so this was not opened automatically.

---

**Title:** CIP-000E: Where next for Cython in GPy?

**Body:**

## Context

GPy ships five optional Cython modules (stationary grads, Cholesky maps/backprop, `symmetrify`, coregionalize, state-space Kalman) with NumPy fallbacks. Packaging and CI (CIP-0003 / 0008 / 000A / 000C) treat that compile surface as a hard constraint.

We verified a bug: `state_space_main.py` does `import state_space_cython` (absolute). The extension builds, but never loads inside the package, so `use_cython=True` is a no-op today. Fix is `from . import state_space_cython`.

## Benchmarks (Claude agent, 2026-11)

Python 3.13, NumPy 2.5, 2-core Linux. Rewrites parity-checked against GPy. × = time relative to Cython (lower is better).

| Function | Size | GPy NumPy fallback | NumPy/BLAS rewrite |
|---|---|---|---|
| Cholesky backprop | N=1000 / 2000 | Python loops, ~600× at N=300 | **0.15× / 0.07×** |
| `lengthscale_grads` | N=3000, Q=10 | 4.2× | **0.15×** |
| `gradients_X` | N=3000, Q=10 | 6.3× | **0.28×** |
| coregionalize `gradient_reduce` | N=5000, D=5 | 2.8× | **0.6×** |
| coregionalize `K` | N=5000 | ~1× | fallback already ties |
| triang maps | M=200 | 80–90× | **~1.1×** |
| `symmetrify` | N=1000 / 3000 | 7–9× | 2–3× / ~0.6× |
| Kalman (import fixed locally) | N=2000 | — | Cython ≈ Python (~765 vs 759 ms) |

Caveat: few cores limit OpenMP; multithreaded BLAS would also scale, so the ranking is expected to hold on larger machines. Multicore confirmation welcome.

## Options (see [CIP-000E](https://github.com/SheffieldML/GPy/blob/cip000E-cython-hygiene/cip/cip000E.md))

| Option | Summary |
|--------|---------|
| **A** | NumPy/BLAS default; **drop Cython** (preferred candidate from these numbers) |
| **B** | Keep Cython; hygiene only (fix import, tests, docs) |
| **C** | Hybrid: rewrites default, Cython escape hatch for one release, then remove |
| **D** | Follow-on: Numba/JAX (or similar) for state-space only |

## Ask

1. Do you still rely on GPy's Cython paths in production (especially SVGP Cholesky param, coregionalize, state-space)?
2. Can anyone re-run the comparison on a multicore Linux box with a good OpenBLAS/MKL build?
3. Preference among A / B / C (and whether D is worth a follow-on)?

Design SoT: CIP-000E on branch `cip000E-cython-hygiene`.
