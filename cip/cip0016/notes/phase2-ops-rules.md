# CIP-0016 Phase 2: ops layer to the rules

Date: 2026-11-29. Task: `backlog/infrastructure/2026-11-29_cip0016-phase2-ops-to-rules.md`.

## What was done

Every existing `*_ops.py` module, plus `GPy/util/sparse_linalg.py`, now takes a
`backend` argument (default `NUMPY`) and computes through `backend.xp` and the
`Backend` primitives. Callers do not change: NumPy stays the default and returns
the same values.

- `GPy/util/backend.py`: two helpers, `as_f64` (float64 array in the backend's
  namespace, traced values stay traced) and `as_scalar` (first element as a 0-d
  array). They replace the `np.asarray` and `float()` coercions.
- `GPy/kern/src/stationary_ops.py`: `_safe_sqrt` in `unscaled_dist` (see
  barriers); `np.clip`, `np.nan_to_num` and `np.minimum` become `xp` calls.
- `GPy/kern/src/rbf_ops.py`, `stationary_cov_ops.py`, `GPy/likelihoods/gaussian_ops.py`:
  scalars via `as_scalar`, arithmetic via `xp`.
- `GPy/kern/src/coregionalize_ops.py`: index-range checks moved to the kernel
  wrapper (`Coregionalize._check_index_range`); the ops function keeps only static
  shape checks.
- `GPy/inference/latent_function_inference/exact_gp_ops.py`: no `float()` on the
  log marginal (NumPy still returns `np.float64`, a `float` subclass); `rbf_log_marginal`
  takes `backend`.
- `GPy/util/sparse_linalg.py`: `lq_factor` uses `backend.qr`; `lq_adjoint` uses
  `backend.solve_triangular(L, S, trans=True)` instead of `np.linalg.solve`;
  `factor_I_plus_AA` uses `backend.cholesky`. `np.linalg` is no longer called directly.
- Tests: `GPy/testing/test_cip0016_phase2_ops_parity.py` (27 tests, JAX
  parity gated on `importorskip("jax")`); `GPy/testing/_jax_support.py` builds the
  JAX backend for it.

## Barriers found

The ops audit (`scripts/ops_audit.py`) reported 0 findings before and after this
phase. It does not see any of the barriers below; each was found by reading the code.
That is a finding about the audit: R3 flags `if` tests that call NumPy, but not
coercions or silent clamping.

| Barrier | Class (CIP-000F) | Where | Resolution |
|---|---|---|---|
| `np.asarray(...)` and `float(...)` on parameter values, which breaks tracing | Control-flow / shape | `rbf_ops`, `stationary_cov_ops`, `stationary_ops`, `gaussian_ops`, `exact_gp_ops` | `as_f64` and `as_scalar`. `as_scalar` is first-element extraction, as before. `exact_gp_ops` noise uses `as_f64` so per-observation noise still broadcasts |
| `sqrt` derivative is infinite at zero distance; `jax.grad` of a stationary kernel gives NaN on the diagonal | Numerical / formulation | `stationary_ops.unscaled_dist` | `_safe_sqrt`: the inner `where` keeps the square root's argument away from zero, so the untaken branch stays finite. A plain `where(r2 == 0, 0, sqrt(r2))` is not enough, because `0 * inf` is NaN in the gradient. Test: `test_rbf_gradient_wrt_inputs_matches_gpy_and_is_finite_at_zero_distance` |
| Data-dependent range check on index values (R3) | Control-flow / shape | `coregionalize_ops.gradient_reduce` | Moved to `Coregionalize._check_index_range`, run before any ops call. Under JAX an out-of-range one-hot gather clamps silently, and a negative index wraps silently in NumPy. The public ops-level error is no longer raised; `test_cython.py` now checks the wrapper |
| Index columns are stored as floats in GPy; the gather needs integers | Numerical / formulation | `coregionalize_ops` | `.astype(int)` at the ops boundary, and at the wrapper before the range check |
| Direct `np.linalg.qr` and `np.linalg.solve` in ops (R6) | Incidental implementation coupling | `sparse_linalg` | `backend.qr`, `backend.solve_triangular` |
| `np.linalg.solve(L.T, S)` for a lower-triangular `L` | Incidental implementation coupling | `lq_adjoint` | Triangular solve with transpose; same values to rounding, cheaper and stable under JAX |

## Bug found and fixed: LQ sign normalisation

`lq_factor(W, normalize_signs=True)` flipped the sign of row `i` of `L` and row
`i` of `Q` for `s_i = sign(L_ii)`. The flip of `L` must be a column flip, `L @ diag(s)`,
so that `L @ Q = W` still holds. With the row flip, `diag(L) > 0` held, but
`L @ Q != W` and `L @ L.T != W @ W.T` whenever the QR diagonal had mixed signs.

- Reach: the production shape `W = [I, F]` in `factor_I_plus_AA(..., "lq")` never
  has mixed signs. Swept over 200 seeds, `L L^T = W W^T` held in all of them, so
  no result in GPy changed. The probe's `lq` versus `stable` agreement was already at rtol 1e-12.
- Fix: `L = L * s[None, :]`, `Q = s[:, None] * Q`. Regression test:
  `test_lq_factor_sign_normalisation_keeps_product` (`W` from seed 12, which has mixed signs).

## Results

| Check | Result |
|---|---|
| `GPy/testing` (full) | 835 passed, 24 skipped |
| `numerical_stability/` | 408 passed, 1 skipped |
| New parity tests | 27 passed, none skipped (JAX 0.10.2, x64) |
| `scripts/ops_audit.py --check` | 0 findings, none new |
| `api_inventory.py --check` | matches |
| `ruff` 0.17.6 check, format, ops banned-imports config | clean |
| `import GPy` imports JAX | no |

Float32 (rule R4). Inputs are upcast to float64, so float32 inputs are computed in
float64 and differ only by input rounding:

| Quantity | Relative error vs float64 |
|---|---|
| RBF Gram from float32 inputs | about 3e-7 |
| Exact GP LML from float32 `K`, `Y`, jitter 1e-8 | about 1.5e-8 |
| Exact GP LML from float32 `K`, `Y`, jitter 1e-4 | about 5.5e-4 |

## Reconciliation with the Phase 1 notes

`cip/cip0016/notes/phase1-sparse-probe.md` listed "make `rbf_ops` and `stationary_ops`
traceable" under Phase 3. CIP-0016 Phase 2 covers the existing `*_ops.py` modules,
so that work is done here. Phase 3 still covers extracting pure functions for the
kernels that have no ops module yet.

## Open items

- The ops audit does not detect coercions (`np.asarray`, `float`) or silent
  clamping. A check for those in ops modules would catch what this review found by hand.
- `to_dict` does not save fixed flags (see the Phase 4e task); unrelated to these modules.
- `factor_I_plus_AA` with `legacy` is still `NotImplementedError` (CIP-0013).
