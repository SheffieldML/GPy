# CIP-0016 closeout: barrier report

Date: 2026-11-30. Feeds: [CIP-0010](../../cip0010.md) transformation-readiness
report (readiness bar, criterion 6) and the GPy 2 backend decision record.

This report summarises what CIP-0016 found about moving GPy's numerical core
to a pure-function, backend-neutral form. It records barriers and evidence.
It does not choose JAX or any other backend, and it does not change the public
API. The phase reports hold the detail:

- Phase 1 (sparse probe): [phase1-sparse-probe.md](phase1-sparse-probe.md)
- Phase 2 (ops layer to the rules): [phase2-ops-rules.md](phase2-ops-rules.md)
- Phase 4 (Laplace and EP experiments): [phase4-experiments.md](phase4-experiments.md)
- Phase 3 (kernel families) and Phase 5 (explicit `rng`): PRs #1363, #1374,
  #1375 and #1376, with backlog tasks under `backlog/infrastructure/`.

## Status of each phase

| Phase | Outcome | Merged |
|---|---|---|
| 0 Audit | Audit script and baseline (10 findings across 7 ops modules); the audit misses coercions and silent clamping (see below) | yes |
| 1 Sparse probe | Collapsed VarDTC as pure `condition` and `predict`; NumPy and JAX parity, gradients and `jit` | yes |
| 2 Ops layer | Every `*_ops.py` and `sparse_linalg` takes a `backend`; NumPy stays the default | yes |
| 3 Kernels | Kernel families extracted as pure functions (traceability of `rbf_ops` and `stationary_ops` was done in Phase 2) | #1363 |
| 4 Likelihoods and inference | Pure likelihood and exact-GP objectives; Laplace and EP as experiments only | #1365, #1366, #1368, #1369 |
| 5 Randomness | Optional `rng` across initialisation, restarts and sampling; default unchanged | #1374, #1375, #1376 |

## Evidence against CIP-0010 readiness criterion 6

Criterion 6 asks for one exact-GP example (RBF log marginal likelihood)
followed by one sparse example, with barriers documented. It does not require a
full JAX port.

| Check | Exact GP (RBF LML) | Sparse (collapsed VarDTC) |
|---|---|---|
| Numerical parity with GPy (NumPy) | `test_exact_log_marginal_matches_numpy_and_jit` and `test_rbf_log_marginal_matches_numpy_under_jax` (Phase 2) | rtol 1e-9 on the log marginal; atol 1e-8 on predictions (Phase 1) |
| JAX value parity | rtol 1e-12 (x64) | rtol 1e-12 on the value, 1e-8 on state (Phase 1) |
| Gradient parity | `test_rbf_derivatives_match_jax_grad_of_k_of_r` (Phase 2) | `jax.grad` vs GPy hand-written gradients, max relative error about 2e-13 |
| `jit` | `test_exact_log_marginal_matches_numpy_and_jit` (Phase 2) | passes for value and gradient |
| Finite gradient at zero distance | Yes, after `_safe_sqrt` (Phase 2) | not applicable |
| float32 | Input rounding only, about 3e-7 on the Gram; LML about 5.5e-4 with jitter 1e-4 (Phase 2) | about 2e-3 to 3e-3 relative LML error with jitter 1e-4 (Phase 1) |

Scope note: the sparse case is collapsed VarDTC with certain inputs and
homoscedastic Gaussian noise, not SVGP. CIP-0010 allows either form for
experiment 2. Uncertain inputs (psi statistics) are not covered. They are a
Phase 3 item and sit with the Bayesian GPLVM experiment (experiment 4), which
CIP-0010 treats as optional.

## Barriers, consolidated

Classes follow CIP-000F Stage 2T.

| Barrier | Class | Where | Resolution |
|---|---|---|---|
| `jitchol` retry loop adds jitter until Cholesky succeeds | Control-flow / shape | `VarDTC`, `util.linalg` | Pure path uses one fixed jitter; the retry stays in the GPy wrapper |
| `float()`, `np.asarray` and `np.errstate` on parameter values | Control-flow / shape | `rbf_ops`, `stationary_cov_ops`, `gaussian_ops`, `exact_gp_ops` | `as_f64` and `as_scalar` helpers in `GPy/util/backend.py` |
| `sqrt` derivative is infinite at zero distance; `jax.grad` gives NaN on the diagonal | Numerical / formulation | `stationary_ops.unscaled_dist` | `_safe_sqrt` with the inner `where`. A plain `where` is not enough because `0 * inf` is NaN |
| Data-dependent index range check | Control-flow / shape | `coregionalize_ops` | Moved to the wrapper. Out-of-range gathers clamp silently under JAX, and negative indices wrap silently in NumPy |
| Index columns stored as floats | Numerical / formulation | `coregionalize_ops` | Cast to integer at the ops boundary |
| `np.linalg.qr` and `solve` called directly | Incidental implementation coupling | `sparse_linalg` | `backend.qr` and `backend.solve_triangular` |
| Triangular system solved with a general solver | Incidental implementation coupling | `lq_adjoint` | Triangular solve with transpose |
| `jnp.linalg.cholesky` returns NaN, not an error, for a non-PD matrix | Numerical / formulation | any `jit` path | No fix. Any JAX path must check for NaN explicitly |
| Unrolled iteration makes compile time grow with the iteration budget | Control-flow / shape | Laplace and EP (Phase 4) | Accepted cost. A 200-sweep EP JIT test took about 79 s to compile |
| Freezing with `xp.where` removes early exit | Control-flow / shape | Laplace and EP (Phase 4) | Accepted. Every step runs the full budget under NumPy too |
| LQ sign normalisation flipped rows, not columns | Bug (fixed) | `sparse_linalg.lq_factor` | Column flip. No GPy result changed on 200 seeds, because the production shape never has mixed signs |
| Uncertain inputs need psi statistics | Architectural | `VarDTC` wrapper | Not done. Phase 3 item, with experiment 4 |
| GPy EP does not terminate on strongly separable data | Architectural (GPy 1 behaviour) | `EP.expectation_propagation` | Not fixed. The pure version has a fixed sweep budget and is documented as a barrier |

Two findings about the tooling:

- `scripts/ops_audit.py` reported 0 findings both before and after Phase 2,
  but review found the coercion barriers by hand. The audit flags `if` tests
  that call NumPy, but not `np.asarray`, `float()` or silent clamping. A
  check for those in ops modules would catch what the hand review found.
- The determinant `FIXME` at `laplace.py:480` is in the unused `LaplaceBlock`
  subclass and is a false alarm. The real gradient-breaking `FIXME-HACK` is at
  `laplace.py:370`, which clips negative `W` for non-log-concave likelihoods.
  It is tracked in `backlog/bugs/2026-11-30_laplace-negative-curvature-clipping.md`.

## Where JAX transformations gave measurable benefit

- Gradients: `jax.grad` through the pure sparse objective matches GPy's hand
  gradients to about 2e-13. For Laplace, the gradient through the unrolled
  iteration matches GPy's `Laplace` gradient to 6e-14 or better after symmetrising
  the raw matrix (`test_laplace_grad_wrt_K_matches_gpy`).
- Correctness: `jit` and `grad` agree with NumPy within the stated tolerances.

Benefit that has not been measured: wall-clock speed, memory, or device
execution. The notes record compile time as a cost, but they do not compare
runtimes against the NumPy path. CIP-0010 requires cases where JAX is measurably
better to be recorded as such. None are recorded yet.

## Where the pure path is not yet a replacement

- EP on separable data. The pure EP does not freeze at N=60, variance 200, and
  its LML (-9.43) differs from the Laplace value (-6.02). We do not yet know
  whether the EP value is wrong. The pure path is a barrier record, not a
  replacement.
- Laplace on separable data is stable and agrees with GPy to 1e-7 or better.
  The pure implementation is an experiment, not a production replacement.

## Findings on operators, state and parameters (CIP-000F Stage 2N)

Not evaluated in CIP-0016. The pure functions return plain arrays in tuple
or `NamedTuple` containers (`SparseConditionedState`). They do not use
`CovarianceOperator`, `ConditionedState` or `ParameterSpec`. That
assessment stays with CIP-000F Stage 2N.

## Inputs to the GPy 2 backend decision record

The record headings come from CIP-0010. The evidence here is partial.

| Heading | Evidence from CIP-0016 | Gap |
|---|---|---|
| Model and posterior abstractions | Pure exact and sparse objectives with explicit state | No operator or `ParameterSpec` assessment |
| Non-variational inference | Laplace and EP run as pure experiments; barriers above | No production decision on which method |
| Numerical linear algebra and custom derivatives | Backend primitives (`cholesky`, `solve_triangular`, `qr`) cover the sparse and Laplace paths; custom `lq_adjoint` not needed under JAX | Only the paths listed above |
| Compilation, batching and device execution | Compile-time cost measured for unrolled loops | No device or batching evaluation |
| Dependency footprint and maintenance | JAX is not imported by `import GPy`; it is installed only in the test environment | Not assessed for a runtime dependency |
| Migration cost for existing users | Public API, `to_dict` and numerical results unchanged throughout | Not assessed for any new backend |

## Implications for GPy 2

1. A single source can serve NumPy and JAX through a thin `Backend` layer.
   The namespace alone is not enough, because `jnp.linalg` has no triangular
   solve (Phase 1).
2. The NumPy path must stay the default. Phase 2 showed that behaviour is
   preserved with that default.
3. The main risks are numerical, not API-level: silent NaN, silent clamping,
   and EP termination. Any successor design needs explicit checks for these.
4. Compile time is a real cost of unrolled iteration. Successor designs that
   use JAX should avoid large unrolled budgets.

## What this report does not decide

- Whether GPy 2 uses JAX or any other backend. The backend decision record
  does that, supported by CIP-0010 and CIP-000F experiments.
- Which of Laplace or EP is the right inference for the probit case.
- Whether the EP value at N=60, variance 200 is correct. It needs a reference
  (quadrature or a sampler) before any conclusion.
- Production changes to `laplace.py` or `expectation_propagation.py`.
