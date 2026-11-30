---
id: "2026-11-30_laplace-negative-curvature-clipping"
title: "Laplace clips negative W to 1e-6 for non-log-concave likelihoods, biasing LML and breaking gradients"
status: "Completed"
priority: "Medium"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "bugs"
related_cips: ["0016"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- laplace
- studentt
- gradients
- numerical
---

# Task: Fix negative curvature (`W < 0`) handling in `Laplace`

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).

## Description

`Laplace._compute_B_statistics` (`GPy/inference/latent_function_inference/laplace.py:363-373`) assumes the negative log-likelihood Hessian \(W = -\nabla^2_f \log p(y \mid f)\) is non-negative so it can form \(B = I + W^{1/2} K W^{1/2}\) via `np.sqrt(W)`. For non-log-concave likelihoods (notably `StudentT`), outliers produce \(W_i < 0\), and GPy currently works around this with a `FIXME-HACK`:

```python
if not log_concave:
    W = np.clip(W, 1e-6, 1e30)
```

Because `mode_computations` clips `W` when forming `K_Wi_i`, `logdet_I_KW`, `I_KW_i`, and `Ki_W_i` while `dW_df` and `dlik_hess_dthetaL` remain unclipped, both the Laplace log marginal likelihood and its gradients are silently wrong whenever any \(W_i < 10^{-6}\).

Note: a separate `# FIXME` at `laplace.py:480` (`LaplaceBlock.mode_computations`) questions the `0.5 * log_B_det` factor; that comment is a false alarm (`B = I_M + KW` already spans all \(M\) stacked latent variables, so `0.5` is right, as in Rasmussen & Williams eq. 3.44). `LaplaceBlock` is unused and untested, though it does have two minor bugs of its own (`sign * logdetB` on line 557 and unconditional clipping of `diag(W)` on lines 427 and 475).

### Reproduction

```python
import numpy as np
import GPy
from GPy.inference.latent_function_inference import Laplace

rng = np.random.default_rng(7)
X = np.sort(rng.uniform(-3, 3, size=(20, 1)), axis=0)
y = 2.0 * np.sin(X[:, 0:1]) + 0.2 * rng.standard_normal((20, 1))
y[5, 0] += 8.0  # outlier triggers W_5 < 0

lik = GPy.likelihoods.StudentT(deg_free=3.0, sigma2=0.1)
m = GPy.core.GP(X, y, GPy.kern.RBF(1, variance=2.0, lengthscale=1.0), lik, inference_method=Laplace())
m.inference_method._mode_finding_tolerance = 1e-12
m.inference_method._mode_finding_max_iter = 200
m.parameters_changed()
# min(W_raw) = -0.05647, clipped to 1e-6
m.checkgrad(verbose=1)
# Fails on gp.Student_T.t_scale2 (analytic 2.7879 vs numerical 2.7959, diff 8.0e-3)
# and gp.Student_T.deg_free (analytic 1.2029 vs numerical 1.2054, diff 2.5e-3);
# kernel gradients also drift (lengthscale diff 2.0e-3, variance diff 6.8e-4).
```

## Acceptance Criteria

- [x] At the mode (`mode_computations`), `Laplace._compute_B_statistics` handles negative entries of \(W\) without clipping when \(K^{-1} + \operatorname{diag}(W) \succ 0\), using the exact unclipped \(W\) for `log_marginal`, `K_Wi_i`, `I_KW_i`, `Ki_W_i`, `dL_dK`, and `dL_dthetaL`.
- [x] During Newton mode finding (`rasm_mode`), search directions remain descent directions (e.g. clamping \(W \ge 0\) or Vanhatalo et al. 2009 damping inside the Newton step only, never in the final mode evaluation).
- [x] When \(I + K \operatorname{diag}(W)\) has non-positive determinant (genuinely indefinite posterior Hessian), `log_marginal` signals an invalid point cleanly (e.g. `-np.inf` / explicit error) instead of returning a silent bogus determinant.
- [x] `m.checkgrad()` passes for `StudentT` + `Laplace` with outliers (where `min(W) < 0`), for both kernel and likelihood hyperparameters.
- [x] Normal prediction (`Posterior._raw_predict`, `Posterior.covariance`) still works when `woodbury_inv` has negative eigenvalues, and any call to `Posterior.woodbury_chol` documents or guards its PD assumption.
- [x] All existing Laplace, likelihood, and INLA tests pass (target `main` / post-1.16.0; not a `1.16.0` rc2 cherry-pick).

## Implementation Notes

Follow GPML 4.2 (`inf/infLaplace.m` and `cov/apx.m:ldB2_exact`):

1. **In `rasm_mode`:** keep \(W \leftarrow \max(W, 0)\) (or Vanhatalo, Jylänki & Vehtari 2009's \(W + \frac{2}{\nu}(\nabla \ell)^2\) for Student-t) only to form the Newton search direction, paired with `_newton_step_size` line search on the true unclipped objective.
2. **In `_compute_B_statistics` (at the mode):**
   - If `np.all(W >= 0)`: keep the existing Cholesky path on \(B = I + W^{1/2} K W^{1/2}\) (bit-identical for all log-concave likelihoods).
   - If `np.any(W < 0)`: form the asymmetric matrix \(A = I + K \operatorname{diag}(W)\) directly without \(\sqrt{W}\) and factor it with LU (`scipy.linalg.lu_factor` / `np.linalg.slogdet`). Check `sign > 0`; if `sign <= 0`, return `logdet = np.inf` (so `log_marginal = -np.inf`). Otherwise compute \(Q = A^{-1} = (I + KW)^{-1}\); then `I_KW_i = Q`, `Ki_W_i = Q @ K` (\((K^{-1} + W)^{-1}\)), and `K_Wi_i = W * Q` (\(\operatorname{diag}(W)(I + K\operatorname{diag}(W))^{-1} = (K + W^{-1})^{-1}\), which is symmetric).
3. **Reference in R-INLA:** R-INLA avoids \(\sqrt{W}\) by working in precision space \(Q^* = Q + \operatorname{diag}(W)\) directly. In GPy's dense-covariance formulation, GPML's LU factorisation of \(I + K \operatorname{diag}(W)\) is the direct equivalent without inverting \(K\).
4. **Posterior compatibility:** `Posterior._raw_predict` and `Posterior.covariance` use `woodbury_inv` directly and do not require it to be positive definite. Only `Posterior.woodbury_chol` (`posterior.py:171`, used by `covariance_between_points`) calls `pdinv(woodbury_inv)`.
5. **Optional follow-up:** clean up or deprecate unused `LaplaceBlock` (`laplace.py:407-558`) in a separate task.

## Related

- CIP: `cip/cip0016.md` (Phase 4d findings in `cip/cip0016/notes/phase4-experiments.md`)
- Prior Laplace bug fix: `backlog/bugs/2026-11-28_laplace-brent-bracket-failure.md`
- References: GPML 4.2 `inf/infLaplace.m` & `cov/apx.m` (`ldB2_exact`); Vanhatalo, Jylänki & Vehtari (2009), "Gaussian process regression with Student-t likelihood", NeurIPS.

## Progress Updates

### 2026-11-30
Task created with Proposed status after auditing `laplace.py` `FIXME`s and checking Laplace/EP gradients during CIP-0016 Phase 4d. Deferred from `1.16.0` (already at `rc2`) because the bug is long-standing (since 2015) and changes numerical outputs for `StudentT` + `Laplace` models.

### 2026-11-30 (fix)

Implemented on branch `fix/laplace-negative-w`:

- `_compute_B_statistics`: no clipping. If all \(W \ge 0\), the Cholesky path is unchanged. If any \(W < 0\), the LU route on \(A = I + K\operatorname{diag}(W)\) is used (`slogdet`; `inv` when `sign > 0`, `pinv` otherwise, with `logdet = inf`). `Ki_W_i` is formed as \(K - K K_{W^{-1}} K\), which is equivalent to \((K^{-1}+W)^{-1}\) in exact arithmetic.
- `mode_computations`: a non-positive determinant returns `log_marginal = -inf` with a `UserWarning` and zero gradients.
- `rasm_mode`: the Newton direction uses the exact \(W\) first. The clipped direction (\(W \ge 10^{-6}\), inside the inverse only) is a fallback when the exact step does not ascend. The old version used clipped \(W\) for the fixed point, so the converged mode was not stationary for the unclipped likelihood. That is why `checkgrad` failed.
- `Posterior.woodbury_chol`: a non-PD `woodbury_inv` raises `np.linalg.LinAlgError` with an explanatory message. Documented in the docstring. Prediction does not use the factor.

Checks:

- Repro (seed 7, StudentT outlier, `min W = -0.061`): `checkgrad` passes, all four ratios 1.000000. The mode residual \(\|\nabla\log p - K^{-1}\hat f\|_\infty\) is 2.4e-7.
- New tests in `GPy/testing/test_laplace_negative_w.py`: 6 pass on this branch, and 5 fail on `origin/main`, so they capture the bug.
- Golden comparison against `origin/main` (Bernoulli probit, Poisson, StudentT without outliers): probit and Poisson outputs (LML, gradients, predictive mean and variance) are bit-identical. StudentT without outliers changes by about 1e-9 in LML and gradients. No \(W\) at the converged mode is below \(10^{-6}\), so the clip was not active there; the difference comes from Newton iterates passing through small \(W\) values, which changes the path to the same mode within mode-finding tolerance.
- Existing Laplace, likelihood, INLA, line-search and skewed-likelihood tests: 72 pass. Full suite: 1118 pass, 23 skipped. The one deselected test is `test_cython.py::test_state_space_cython_removed`, which fails only because of a stale gitignored `state_space_cython` artifact in the workspace (same as the EP task).
- `PARAMZ_INVENTORY.txt` regenerated (line numbers in `laplace.py` moved). API inventory unchanged.
- Ruff 0.17.6 check and format pass on changed files.

Not done (out of scope): `LaplaceBlock` cleanup (unused; unconditional clip at its `diag(W)` lines and `sign * logdetB`), tracked as the optional follow-up above.
