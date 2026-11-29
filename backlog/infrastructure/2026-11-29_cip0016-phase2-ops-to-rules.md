---
id: 2026-11-29_cip0016-phase2-ops-to-rules
title: "CIP-0016 Phase 2 — ops layer to the eight rules, linear-algebra layer, JAX parity"
status: Completed
priority: High
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0016"
owner: Neil Lawrence
dependencies:
- 2026-11-28_cip0016-phase1-sparse-probe
- 2026-11-28_cip0016-phase2-vardtc-ops-delegation
tags:
- backlog
- cip0016
- jax
---

# Task: CIP-0016 Phase 2 — ops layer to the eight rules

## Description

CIP-0016 Phase 2 has three parts: bring the existing `*_ops.py` modules to the eight ops rules, add the optional JAX parity job to CI, and add the linear-algebra layer (rule R6).

The audit script (`scripts/ops_audit.py`) reports no findings, but it is heuristic. It cannot see the things that break JAX: `np.asarray` coercions of traced values, `float()` on parameters, data-dependent `if` tests on index values, a sqrt whose derivative is infinite at zero, and NumPy-only linear algebra. This task reads each module against the rules and fixes what the audit misses. The NumPy default stays, so kernel, likelihood and inference callers do not change.

The earlier task `2026-11-28_cip0016-phase2-vardtc-ops-delegation` is the VarDTC delegation step of the same CIP phase and is already Completed.

## Modules in scope

From `scripts/ops_audit_baseline.json`:

- `GPy/inference/latent_function_inference/exact_gp_ops.py`
- `GPy/inference/latent_function_inference/var_dtc_ops.py` (Phase 1 and the VarDTC step; JAX parity already tested)
- `GPy/kern/src/rbf_ops.py`
- `GPy/kern/src/stationary_ops.py`
- `GPy/kern/src/stationary_cov_ops.py`
- `GPy/kern/src/coregionalize_ops.py`
- `GPy/likelihoods/gaussian_ops.py`
- `GPy/util/sparse_linalg.py`

## Acceptance Criteria

- [x] Every module above is read against R1–R8, and each finding the audit missed is fixed or recorded in `cip/cip0016/notes/phase2-ops-rules.md`.
- [x] Every public ops function takes `backend` (default `NUMPY`) and returns the same NumPy values as before.
- [x] Ops modules use `backend.xp` and the `Backend` primitives only. No direct `numpy.linalg`, `scipy` or `GPy.util.linalg` calls, and no `np.asarray` or `float()` on values that may be traced.
- [x] The `Backend` covers the linear algebra the ops need: Cholesky, triangular solves (with transpose), QR, and the LQ factor through QR. `lq_factor` and `lq_adjoint` go through it.
- [x] Data-dependent value checks (for example index ranges) move out of ops functions into a named non-ops helper (R3).
- [x] The `sqrt` in the distance functions is safe under `jax.grad` at zero distance (no NaN from the diagonal).
- [x] Per-module JAX parity tests: float64 value parity with NumPy; `jax.grad` against the hand-written gradients (or central finite differences where none exists); `jax.jit`; `jax.vmap` where batching is meaningful. Skipped without JAX.
- [x] float32 behaviour recorded in the notes, not asserted tight.
- [x] The optional JAX parity CI job runs the new tests (`test_cip0016_phase2_ops_parity.py` added to the `jax-parity` job).
- [x] `scripts/ops_audit.py --check` clean; existing `GPy/testing` suite green (835 passed, 24 skipped); `numerical_stability/` green (408 passed, 1 skipped).
- [x] `import GPy` does not import JAX.

## Implementation Notes

- Dependencies between modules: `rbf_ops` calls `stationary_ops`; `exact_gp_ops.rbf_log_marginal` calls `rbf_ops.K`, so the backend must pass through them.
- Known traps, from reading the code:
  - `stationary_ops.unscaled_dist` takes `sqrt(r2)` with `r2` zero on the diagonal. Its derivative is infinite there, so `jax.grad` gives NaN. Use a double `where`: replace zero `r2` by 1 before the square root, then restore zero.
  - `_variance` and `gaussian_ops` call `float(np.asarray(variance)...)`. That breaks tracing of parameters. Keep the value as a 0-d array of the backend.
  - `coregionalize_ops.gradient_reduce` raises on out-of-range index values, which is a data-dependent branch.
  - `sparse_linalg.lq_factor` and `lq_adjoint` use `np.linalg` directly. The `lq_adjoint` general solve is a lower-triangular solve with transpose, so it fits `solve_triangular`.
- `factor_I_plus_AA` is used by `var_dtc.py` and `fitc.py` on NumPy only. It keeps a NumPy default and gains a `backend` argument.

## Related

- CIP: 0016 (Phase 2; rules R1–R8; parity mechanism)
- Notes: `cip/cip0016/notes/phase2-ops-rules.md`

## Progress Updates

### 2026-11-29

Task created In Progress. The optional JAX CI job is already in place (commit `f8e2814f`).

Module review and changes (all in `GPy/`): `backend.py` gains `as_f64` and `as_scalar`; `stationary_ops`, `rbf_ops`, `stationary_cov_ops`, `gaussian_ops`, `exact_gp_ops`, `coregionalize_ops` and `sparse_linalg` take `backend`. The index-range check moved to `Coregionalize._check_index_range`.

Findings the audit missed: the `np.asarray`/`float()` coercions, the infinite derivative of `sqrt` at zero distance (fixed with `_safe_sqrt`), the range check in `coregionalize_ops` (moved), and direct `np.linalg` use in `sparse_linalg`. Writing the parity tests found a real bug: `lq_factor` sign normalisation flipped rows of `L` instead of columns, so `L @ Q != W` for mixed-sign QR diagonals. The production shape `[I, F]` never produces mixed signs, so no GPy result changed. Fixed with a regression test.

Verification: 27 new parity tests pass (JAX 0.10.2, x64); full `GPy/testing` 835 passed, 24 skipped; `numerical_stability/` 408 passed, 1 skipped; ruff 0.17.6 check, format and ops-config clean; `ops_audit --check` clean; `api_inventory --check` matches; `import GPy` does not import JAX.

Scope note: `cip/cip0016/notes/phase1-sparse-probe.md` put `rbf_ops`/`stationary_ops` traceability under Phase 3. CIP-0016 Phase 2 covers existing ops modules, so it is done here; Phase 3 remains kernel families without an ops module yet.

Not done: changes are committed locally on `cip0017-phase0-inventory` but not pushed to PR #1355.
