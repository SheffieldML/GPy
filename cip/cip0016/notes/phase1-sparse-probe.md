# CIP-0016 Phase 1: sparse probe report

Date: 2026-11-28. Task: `backlog/infrastructure/2026-11-28_cip0016-phase1-sparse-probe.md`.

## What was built

- `GPy/inference/latent_function_inference/var_dtc_ops.py`: the collapsed
  VarDTC objective (certain inputs, homoscedastic Gaussian noise, RBF kernel,
  `stable` and `lq` modes) as pure functions `condition` and `predict`, with a
  tuple-shaped `SparseConditionedState`. `VarDTC` itself is unchanged.
- `GPy/testing/test_cip0016_sparse_probe.py`: NumPy parity against
  `SparseGPRegression`; JAX parity (gated on `importorskip("jax")`).
- No JAX dependency was added to package metadata. JAX was installed only in an
  isolated venv (`jax 0.10.2`, Python 3.11).

## Results

| Check | Result |
|---|---|
| NumPy ops vs `SparseGPRegression` log marginal | rtol 1e-9, both modes |
| Predictive mean and noiseless variance vs GPy | atol 1e-8 |
| `stable` vs `lq` log marginal | rtol 1e-12 |
| JAX (x64) value and all state arrays vs NumPy | rtol 1e-12 value, 1e-8 state |
| `jax.grad` vs GPy hand-written gradients (variance, lengthscale, noise) | max relative error about 2e-13, both modes |
| `jax.jit` of value and grad | passes |
| float32, `const_jitter=1e-4` | relative LML error about 2e-3 to 3e-3 (recorded, not tight) |
| Ill-conditioned case (N=200, M=40, noise 1e-6), NumPy | `stable` and `lq` agree to about 1e-12 relative; no separation observed at this size |

The `lq` mode needed no custom VJP: `jax.grad` through `jnp.linalg.qr` of the
tall matrix `[I, F]^T` agrees with the hand-written gradients. The hand-written
`lq_adjoint` (Seeger section 4.3) is therefore not required by a JAX path and
stays as the NumPy reference (rule R8).

## Barrier table (CIP-000F classes)

| Barrier | Class | Where | Resolution in the probe |
|---|---|---|---|
| `jitchol` retry loop (adds jitter until Cholesky succeeds) | Control-flow / shape | `VarDTC`, `util.linalg` | Single fixed `const_jitter`; no retry. Retry stays in the GPy wrapper. |
| `dtrtrs`, `dpotrs`, `dpotri` SciPy LAPACK wrappers | Incidental implementation coupling | `VarDTC`, `util.linalg` | Replaced by `Backend.solve_triangular`; explicit inverses `LB^{-1}`, `Lm^{-1}` for the posterior. |
| `diag.add` view mutation | Incidental implementation coupling | `VarDTC` | `+ jitter * eye`. |
| `np.linalg.qr` plus `s[s == 0.0] = 1.0` sign fix (mutation) | Incidental implementation coupling | `sparse_linalg.lq_factor` | `xp.where` on the diagonal sign. |
| `rbf_ops.K` calls `float(variance)`, `np.errstate`, `np.minimum` clip | Incidental implementation coupling | `rbf_ops`, `stationary_ops` | Probe uses its own `rbf_gram`. Phase 3 must make `rbf_ops` traceable; this is the first real change the kernel ops need. |
| Dict-valued conditioned state | Control-flow / shape | `exact_gp_ops` | Tuple of arrays (`NamedTuple`) works under `jit` as a pytree. |
| float32 | Numerical / formulation | all | About 3e-3 relative LML error with a larger jitter; policy stays "float64 unless stated" (R4). |
| `legacy` mode | n/a | `sparse_linalg` | Raises `NotImplementedError`, as in GPy. |
| `Posterior` object, `Param`/`ObsAr` unwrapping, `mean_function`, `Y_metadata`, missing data, uncertain inputs (`psi2`) | Incidental implementation coupling | `VarDTC` wrapper | Out of probe scope; they stay in the wrapper. Uncertain inputs need psi statistics ops, a Phase 3 item. |
| Fundamental modelling constraint | none | | None found for the collapsed sparse objective. |

## Decision: array-namespace mechanism

Adopt the **alias mechanism, expressed as a `Backend`**: ops functions take a
`backend` argument (default NumPy) carrying `xp` and the three linear-algebra
callables `cholesky`, `solve_triangular`, `qr`. The probe ran one source under
NumPy and JAX with value, gradient and `jit` parity, so separate
`jax.numpy` twins are not needed.

Reasons, and what it costs:

- The array namespace alone was not enough. `jnp.linalg` has `cholesky` and
  `qr` but no triangular solve, which lives in `jax.scipy.linalg`; NumPy needs
  `scipy.linalg`. The thin layer of rule R6 is what makes the single source
  work.
- JAX is never imported by package code. The JAX backend is built in the test.
- Cost: every ops function threads a `backend` argument, and code must use
  `xp.where`, `xp.maximum` and `xp.concatenate` rather than masks and slice
  assignment. The Phase 0 audit already enforces the second part.

## Consequences for CIP-0010 readiness

The bar was exact-GP LML plus one sparse case. Both now have value, gradient
and `jit` parity under JAX. Laplace and EP remain experiment 3.

## Follow-ups

- Phase 2: move `Backend` into the shared linear-algebra layer rather than
  `var_dtc_ops`, and migrate the existing ops modules to take it.
- Phase 3: make `rbf_ops` and `stationary_ops` traceable (remove `float()`,
  `errstate`, `fill_diagonal`).
- Decide whether `VarDTC.inference` should delegate to `var_dtc_ops.condition`
  for the certain-inputs, homoscedastic case. Not done here: the wrapper is
  unchanged.
