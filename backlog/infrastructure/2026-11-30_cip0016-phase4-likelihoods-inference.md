---
id: 2026-11-30_cip0016-phase4-likelihoods-inference
title: "CIP-0016 Phase 4 — likelihoods and inference as pure functions"
status: Completed
priority: Medium
created: "2026-11-30"
last_updated: "2026-11-30"
category: infrastructure
related_cips:
- "0016"
owner: Neil Lawrence
dependencies:
- 2026-11-30_cip0016-phase3-kernel-families
tags:
- backlog
- cip0016
- jax
---

# Task: CIP-0016 Phase 4 — likelihoods and inference as pure functions

## Description

CIP-0016 Phase 4 (`cip/cip0016.md`) extracts pure `logpdf` and moment functions for the likelihoods, and turns the exact GP and sparse objectives into pure functions with explicit state. Laplace and EP follow as experiments, and they report before any commitment to the design.

Phase 1 already gave the sparse VarDTC objective pure functions (`GPy/inference/latent_function_inference/var_dtc_ops.py`). The exact GP objective already has `log_marginal_and_gradients` in `exact_gp_ops.py`. Phase 4 therefore covers the remaining likelihood work, the explicit state containers, and the two experiments.

This is a proposed split. Each slice gets its own PR, and the slices are reviewed before any of them starts. The slices are sized so each one can be checked against the current NumPy behaviour.

## Proposed slices

- **4a. Gaussian moments and link ops.** Extend `GPy/likelihoods/gaussian_ops.py` (currently `logpdf_link`, `dlogpdf_dlink`) with `moments_match_ep` and the predictive mean, each taking `backend` (rule R6). The class delegates. Golden values from before the refactor must match.
- **4b. Bernoulli and Poisson logpdf and link derivatives.** One module each (`bernoulli_ops.py`, `poisson_ops.py`), with `logpdf`, `dlogpdf_dlink`, `d2logpdf_dlink2`, `d3logpdf_dlink3`, and the EP moments for Bernoulli. The remaining likelihoods follow in later slices, one family per PR.
- **4c. Exact GP explicit state.** Turn `exact_gp_ops.log_marginal_and_gradients` into a conditioned-state container (Cholesky, alpha, log determinant) that holds the posterior quantities, with `condition` and `predict` as pure functions, following the `var_dtc_ops.py` pattern.
- **4d. Laplace and EP experiments.** Write the Laplace mode-finding and EP site update as pure functions in a standalone experiment, with JAX parity. Report the barriers (jit, control flow, tolerance) in `cip/cip0016/notes/phase4-experiments.md` before any production change. Per the CIP, this slice does not change `laplace.py` or `expectation_propagation.py`.

## Acceptance criteria (per slice)

- [ ] Each ops function takes `backend` (rule R6), returns float64 (rule R4), and uses no `np.asarray` or `float()` on traced values.
- [ ] The class delegates to the ops, and the NumPy default is unchanged.
- [ ] Golden values from before the refactor match after it (values and gradients), for the family in the slice.
- [ ] Derivatives match central finite differences of the ops function.
- [ ] JAX parity: `jit` and `jax.grad` against NumPy (skipped without JAX).
- [ ] float32 input returns float64.
- [ ] Ops audit baseline, paramz inventory and API inventory checks pass; ruff clean.

## Decisions (2026-11-30)

- **Family order (4b onward):** Bernoulli and Poisson first, then one family per PR.
- **4c:** `exact_gp_ops.log_marginal_and_gradients` stays. The state container sits beside it.
- **4d gating:** the report only records the barriers. It does not choose Laplace or EP. That choice comes later.
- **4d timing:** after 4c, reusing the state container.

## Slice 4a status

Implemented on branch `cip0016-phase4a-gaussian-ops`, not yet pushed.

- `gaussian_ops.moments_match_ep` takes `backend` (rule R6). `Gaussian.moments_match_ep` delegates to it.
- The predictive mean in `Gaussian` is the identity (`return mu`), so there is no arithmetic to extract. It stays on the class, and this slice does not add an ops function for it.
- Golden values: 32 arrays (scalar, length-1 and vector inputs, four variances, plus the predictive mean) are bit-identical to the pre-change code.
- Tests: `GPy/testing/test_cip0016_phase4a_gaussian_ops.py`. They check the closed form against quadrature of the tilted density, class delegation, length-1 shapes, float32 input, and JAX jit and gradient parity against finite differences.
- Full `GPy/testing` suite: 1034 passed, 23 skipped, once `PARAMZ_INVENTORY.txt` was regenerated for the moved `gaussian.py` line numbers.

## Slice 4b status

Implemented on branch `cip0016-phase4b-poisson-bernoulli`, stacked on `cip0016-phase4a-gaussian-ops`, not yet pushed.

- `poisson_ops` covers the Log-link `logpdf`, `dlogpdf_df`, `d2logpdf_df2` and `d3logpdf_df3`, and the link-space `logpdf_link`, `dlogpdf_dlink`, `d2logpdf_dlink2` and `d3logpdf_dlink3`. The factorial term `gammaln(y+1)` is supplied by the caller, because the backend has no special functions. The `np.errstate` contexts stay on the class.
- `bernoulli_ops` covers the link-space `logpdf_link`, `dlogpdf_dlink`, `d2logpdf_dlink2` and `d3logpdf_dlink3`.
- Deferred: the Bernoulli probit paths and the EP moments. Both need special functions (`log_ndtr`, Cody helpers), which the backend does not provide. This needs a design decision about how special functions enter the backend-generic layer.
- Golden values: 16 arrays (Poisson and link-space Bernoulli, both label conventions) are bit-identical to the pre-change code.
- Tests: `GPy/testing/test_cip0016_phase4b_poisson_bernoulli_ops.py`. They check each derivative against central differences of the previous level, the zero-rate edge case, float32 input returning float64, class delegation, and JAX jit and gradient parity.
- `scripts/ops_audit_baseline.json` regenerated to list the two new ops modules.
- Full `GPy/testing` suite: 1047 passed, 23 skipped.

## Slice 4b-probit status

Implemented on branch `cip0016-phase4b-probit`, stacked on `cip0016-phase4b-poisson-bernoulli`, not yet pushed.

- `Backend` gains a `special` field (`Special` NamedTuple: `log_ndtr`, `ndtr`, `log_cdf_normal`, `deriv_log_cdf_normal`). `NUMPY` binds SciPy's `log_ndtr` and `ndtr`, and the Cody helpers from `normal_cdf_ops` through `partial(..., np)`. The three `Backend(...)` construction sites pass `jax_special(jnp)` in the tests.
- `GPy/util/normal_cdf_ops.py` holds the Cody erf-based log-CDF and derivative as branch-free `xp.where` code, so it vectorises and emits no warnings from unselected lanes. `univariate_Gaussian` now delegates to it.
- `bernoulli_ops` now covers the probit and Heaviside latent-space `logpdf`, `dlogpdf_df`, `d2logpdf_df2` and `d3logpdf_df3`, EP moment matching (probit with Seeger's Q-rewrite for the z<0 tail, Heaviside as a truncated normal), variational expectations (Gauss-Hermite), and predictive means. Sigma2 is capped at `1/tau`, and non-finite or non-positive values are floored at `_TINY`.
- `bernoulli.py` delegates these paths to ops. It keeps label validation, the `ValueError` for unsupported links, the `gh_points` and `gh_w/sqrt(pi)` handling, and the `errstate` and shape checks on the class.
- Golden values: 21 arrays (probit and Heaviside logpdf, derivatives, EP, variational, predictive) and 16 arrays from 4b are bit-identical to the pre-change code.
- Tests: `GPy/testing/test_cip0016_phase4b_probit_ops.py` (27 tests). They cover Cody against SciPy, derivative forms, vectorised against scalar, the left tail, EP against quadrature (probit) and a truncated-normal closed form (Heaviside), warning-free evaluation on the extended grid, variational FD, class delegation, and JAX jit and grad parity.
- Latent-space probit uses SciPy `log_ndtr`, while EP moments use the Cody helpers. The two differ in tail accuracy, so they are not interchangeable.
- `scripts/ops_audit_baseline.json` regenerated to list `normal_cdf_ops.py`. Ops audit, `paramz_inventory` and `api_inventory` checks all pass.
- Full `GPy/testing` suite: 1074 passed, 23 skipped.

## Slice 4c status

Implemented on branch `cip0016-phase4c-exact-state`, stacked on `cip0016-phase4b-probit`, not yet pushed.

- `exact_gp_ops` adds `ExactConditionedState(L, alpha, log_det)`, a NamedTuple (rule R7). `condition(K, Y, noise_variance, jitter, backend)` returns the log marginal and the state. `predict(state, Kxz, Kxx_diag, backend)` returns the latent predictive mean and variance.
- `log_marginal_and_gradients` delegates to `condition` and keeps its return values. `ExactGaussianInference` is unchanged.
- Golden values: 85 arrays (values and gradients) are bit-identical to the pre-change code.
- Tests: `GPy/testing/test_cip0016_phase4c_exact_state.py` (18 tests). They match `GPRegression` for the log likelihood and the noiseless predictive mean and variance, check the variance against an explicit inverse, check the state's fields, check the 1-d and multi-output shapes, check finite differences of `dL_dK` and of the noise gradient, check float32 input returning float64, and check JAX jit, `jax.grad` and pytree parity.

## Slice 4d status

Implemented on branch `cip0016-phase4d-laplace-ep`, stacked on `cip0016-phase4c-exact-state`, not yet pushed. The experiment does not choose Laplace or EP.

- The experiment is `cip/cip0016/experiments/phase4_laplace_ep.py`, outside the package. It has `laplace_mode` (stable Newton, Algorithm 3.1) and `ep_parallel` (parallel EP sites), both with a fixed budget, freezing with `xp.where`, and both taking `backend`.
- `laplace.py` and `expectation_propagation.py` are unchanged, as the CIP requires.
- Parity with GPy on non-separable data: LML differences of at most 3e-11 over an 18-setting probe. Laplace freezes in 5 to 6 iterations, and EP in 7 to 26 sweeps.
- Barriers, recorded in `cip/cip0016/notes/phase4-experiments.md`. The main ones: on separable data parallel EP does not freeze (N=60, variance 200, 500 sweeps), and GPy's EP has no iteration cap and does not return there. JAX's Cholesky returns NaN on a non-PD matrix, under `jit` as well, where NumPy's `jitchol` raises. The unrolled budget sets the `jit` compile time.
- Tests: `GPy/testing/test_cip0016_phase4d_laplace_ep.py` (21 tests). They cover GPy parity, freezing, JAX value and `jit` parity, `jax.grad` parity against GPy's `dL_dK` and kernel gradients for both Laplace and tightly converged EP (and finite differences), float32 input, the default backend, and a no-randomness and no-`while` source check on the solvers.

## Related

- CIP: `cip/cip0016.md` (Phase 4)
- Previous: `backlog/infrastructure/2026-11-30_cip0016-phase3-kernel-families.md`
- Phase 1 decision gate: `cip/cip0016/notes/phase1-sparse-probe.md`
