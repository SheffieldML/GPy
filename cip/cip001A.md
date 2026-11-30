---
author: Neil Lawrence
created: "2026-11-30"
id: "001A"
last_updated: "2026-11-30"
status: "Proposed"
compressed: false
related_requirements: ["0001", "0003"]
related_cips: ["000E", "0010", "0012", "0017"]
tags:
- cip
- state-space
- kalman
- sde
- inference
- jax
- pytorch
title: "Modernizing State-Space Gaussian Process Models"
---

# CIP-001A: Modernizing State-Space Gaussian Process Models

## Status

- [x] Proposed - Initial idea documented
- [ ] Accepted - Approved, ready to start work
- [ ] In Progress - Actively being implemented
- [ ] Implemented - Work complete, awaiting verification
- [ ] Closed - Verified and complete
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

GPy includes a working \(O(N m^3)\) state-space Gaussian process implementation (`GPy.models.StateSpace` in `GPy/models/state_space_model.py`, backed by `GPy/models/state_space_main.py` and the `sde_*` kernels in `GPy/kern/src/`). All 18 existing tests pass and match `GPy.models.GPRegression` on log marginal likelihood, gradients, predictive means, predictive variances, and quantiles.

However, the implementation carries a decade of legacy clutter: an unused 2013 prototype (`GPy/models/state_space.py`), dead Cython toggle scaffolding left over after CIP-000E removed `state_space_cython`, a test file (`state_space_main_tests.py`) that default `pytest` discovery skips, and a monolithic 4,190-line `state_space_main.py`. Architecturally, `StateSpace` bypasses GPy's `InferenceMethod` / `Posterior` abstraction, supports only 1D single-output Gaussian regression, and relies on hand-coded sensitivity propagation.

This CIP lays out a phased plan staged across two release lines:
- **1.16 series (NumPy/SciPy, `paramz`, GPy1 compatible):** Clean up the legacy surface, refactor the Kalman filter and Rauch–Tung–Striebel (RTS) smoother into a pure-functional numerical engine, and integrate state-space inference with GPy's standard `InferenceMethod` and `Likelihood` hierarchy (enabling non-Gaussian likelihoods via iterated Kalman smoothing as in BayesNewton).
- **1.20 series (`main`, pytree parameters per CIP-0017, JAX/PyTorch compatible):** Port the pure-functional engine to the pytree parameter layer and JAX/PyTorch array backends, enabling automatic differentiation through the Kalman filter (retiring hand-coded sensitivity propagation on autodiff backends), parallel-in-time associative-scan filtering, and spatiotemporal / multi-output extensions.

## Motivation

- **Working code hidden behind dead artifacts.** Two `StateSpace` classes exist in `GPy/models/` (`state_space.py` and `state_space_model.py`), `state_space_setup.py` and `reload(ssm)` remain in place even though `state_space_cython` was removed in CIP-000E Phase 2, and `GPy/testing/state_space_main_tests.py` is invisible to default `pytest` collection.
- **Unmaintainable monolith.** `GPy/models/state_space_main.py` spans ~4,190 lines in a single module mixing discrete/continuous discretization, standard and SVD-stabilized Kalman filtering, RTS smoothing, analytical gradient propagation, and legacy Cython compatibility shims.
- **Disconnected from GPy's inference architecture.** `StateSpace` inherits directly from `Model` rather than `GP` and does not use `InferenceMethod` or `Posterior`. As a result, it cannot compose with GPy's non-Gaussian likelihoods (Bernoulli, Poisson, Student-t, etc.) or standard inference tooling.
- **Gap relative to modern state-space GP practice.** Simo Särkkä's group at Aalto (who originally contributed GPy's state-space code) has since unified non-Gaussian state-space GP inference via iterated Gauss–Newton Kalman smoothing (BayesNewton; Wilkinson, Särkkä & Solin, 2023) and extended state-space GPs to spatiotemporal and multi-output settings. Bringing GPy's state-space engine onto a clean, modular foundation makes these capabilities straightforward to add without breaking existing users.

## Detailed Description

### Current State of the Codebase

The existing implementation converts 1D stationary and non-stationary GPs into linear time-invariant (LTI) stochastic differential equations (SDEs) following Särkkä, Solin & Hartikainen (2013):
\[
\frac{\mathrm{d}\mathbf{f}(t)}{\mathrm{d}t} = \mathbf{F}\,\mathbf{f}(t) + \mathbf{L}\,\mathbf{w}(t), \qquad y_k = \mathbf{H}\,\mathbf{f}(t_k) + \varepsilon_k
\]
with stationary covariance \(\mathbf{P}_\infty\) solving \(\mathbf{F}\mathbf{P}_\infty + \mathbf{P}_\infty\mathbf{F}^\top + \mathbf{L}\mathbf{Q}_c\mathbf{L}^\top = \mathbf{0}\).

- **Exported model:** `GPy.models.StateSpace` (`GPy/models/state_space_model.py`).
- **SDE kernels:** `sde_Matern32`, `sde_Matern52`, `sde_Exponential`, `sde_RBF`, `sde_RatQuad`, `sde_StdPeriodic`, `sde_Linear`, `sde_Brownian`, `sde_White`, `sde_Bias`, plus `Add.sde()` and `Prod.sde()`.
- **Core engine:** `GPy/models/state_space_main.py` implements exact discretization (\(\mathbf{A}_k = \exp(\mathbf{F}\Delta t_k)\), \(\mathbf{Q}_k = \mathbf{P}_\infty - \mathbf{A}_k \mathbf{P}_\infty \mathbf{A}_k^\top\)), forward Kalman filtering, backward RTS smoothing, SVD-stabilized filtering, and analytical gradient propagation with respect to \((\mathbf{F}, \mathbf{Q}_c, \mathbf{P}_\infty, \sigma^2)\).
- **Dead files / shims:** `GPy/models/state_space.py` (unexported 2013 prototype), `GPy/models/state_space_setup.py` (`use_cython = False`), and `use_cython` / `reload(ssm)` logic in `state_space_model.py`.

### Target Architecture and Release-Line Staging

We stage modernization across the **1.16 series** (Phases 1–3) and **1.20 / JAX–PyTorch** (Phase 4) so that every improvement ships safely to GPy 1.16 users first and ports mechanically to 1.20 without rewriting the numerical core.

#### Design Boundary for 1.16 → 1.20 / JAX–PyTorch Portability
To ensure the 1.16 refactor translates cleanly to CIP-0017 (pytree parameters) and JAX/PyTorch backends, Phases 1–3 enforce three invariants:
1. **Pure-functional numerical core:** All functions in `GPy/inference/state_space/` take arrays in and return arrays out—no in-place mutation of `paramz` parameters, no module-level mutable globals (`state_space_setup.use_cython`, `tmp_buffer`), and no `importlib.reload`.
2. **Forward SDE separated from analytical derivatives:** Kernels expose forward state-space matrices `(F, L, Qc, H, Pinf)` separately from their analytical partial derivatives `(dF, dQc, dPinf)` (while keeping `kern.sde()` backward-compatible). In 1.16, NumPy/SciPy uses the analytical derivatives; in 1.20, JAX and PyTorch differentiate through the forward matrices and Kalman filter directly.
3. **Explicit linear-algebra and scan boundaries:** Matrix exponential, Cholesky/SVD solves, and the time-step loop are isolated behind small helper functions so 1.20 can swap in `jax.scipy.linalg.expm`, `torch.linalg.matrix_exp`, or `jax.lax.associative_scan` without changing model or inference logic.

#### Phase 1 (1.16 series): Cleanup and CI Integration
- Remove `GPy/models/state_space.py` (unexported prototype) and `GPy/models/state_space_setup.py`.
- Deprecate and ignore the `use_cython` keyword argument on `StateSpace.__init__` (issuing a `DeprecationWarning` if passed as `True`), and remove `reload(ssm)` and `cython_code_available` branches.
- Rename `GPy/testing/state_space_main_tests.py` to `GPy/testing/test_state_space_main.py` so `pytest` runs all 18 state-space tests in CI.
- Clean up `GPy/examples/state_space.py` so it runs cleanly with current `GPy.models.StateSpace`.

#### Phase 2 (1.16 series): Modularize the Kalman / RTS Engine
Break `GPy/models/state_space_main.py` into a dedicated pure-functional subpackage `GPy/inference/state_space/` (with `GPy/models/state_space_main.py` retained as a thin backward-compatible re-export shim):
- `discretize.py`: LTI SDE discretization (\(\mathbf{A}_k, \mathbf{Q}_k\)), Lyapunov/matrix-exponential helpers, and balancing.
- `kalman.py`: Forward Kalman filter (standard and SVD/square-root stabilized) returning log marginal likelihood and filtered states.
- `smoother.py`: Backward RTS smoother and prediction at arbitrary test points \(X_*\).
- `gradients.py`: Analytical sensitivity propagation for \((\mathrm{d}\mathbf{F}, \mathrm{d}\mathbf{Q}_c, \mathrm{d}\mathbf{P}_\infty, \mathrm{d}\mathbf{R})\) used on the NumPy/SciPy 1.16 path.

Numerical stability fixes from CIP-0012 (such as PSD matrix inversion regularization) remain preserved and explicitly unit-tested.

#### Phase 3 (1.16 series): Standard `InferenceMethod` and Non-Gaussian Likelihoods
Introduce `StateSpaceExactInference` and `StateSpacePosterior` under `GPy/inference/latent_function_inference/` (or `GPy/inference/state_space/`) conforming to GPy's `InferenceMethod` contract:
- `StateSpace` delegates inference to `StateSpaceExactInference` for Gaussian likelihoods.
- Add an iterated Kalman smoothing inference engine (`StateSpaceIteratedInference`) implementing the BayesNewton / Gauss–Newton framework (Wilkinson, Särkkä & Solin, 2023):
  - Maintains Gaussian site parameters \((\tilde{\mathbf{y}}, \tilde{\mathbf{v}})\) representing pseudo-observations at each time step \(t_k\).
  - Each outer iteration updates site parameters via Laplace, EP, or natural-gradient VI moment matching against any scalar GPy `Likelihood`.
  - Each inner step runs the linear-Gaussian Kalman filter and RTS smoother in \(O(N m^3)\) time.

#### Phase 4 (1.20 series & JAX/PyTorch): Pytree Parameters, Autodiff, Parallel Scan, and Spatiotemporal Extensions
Once Phases 1–3 are integrated in the 1.16 series and merged forward to `main` (1.20):
- **Pytree parameter layer (CIP-0017):** Migrate `StateSpace` and `sde_*` kernels off `paramz` onto the 1.20 pytree parameter layer.
- **JAX and PyTorch compatibility:** Run `GPy/inference/state_space/` over JAX (`jnp` / `jax.scipy.linalg`) and PyTorch (`torch` / `torch.linalg`) arrays, using autodiff through the Kalman filter so hand-coded `dF`, `dQc`, `dPinf` derivatives are no longer required for new kernels.
- **Parallel-in-time filtering/smoothing:** Implement the associative-scan formulation (Särkkä & García-Fernández, 2021) for \(O(\log N)\) parallel depth on JAX (`jax.lax.associative_scan`) and PyTorch.
- **Spatiotemporal and multi-output extensions:** Extend the SDE interface to multi-output / Kronecker-structured state-space models (e.g., linear coregionalization over temporal SDEs and separable spatiotemporal kernels \(k(x, x') k_t(t, t')\)).

## Implementation Plan

1. **Phase 1 — Cleanup and CI Integration**:
   - Remove `GPy/models/state_space.py` and `GPy/models/state_space_setup.py`.
   - Clean up `use_cython` / `reload(ssm)` in `GPy/models/state_space_model.py` and `GPy/models/state_space_main.py`.
   - Rename `GPy/testing/state_space_main_tests.py` to `GPy/testing/test_state_space_main.py` and update imports in `test_gpy_kernels_state_space.py`.
   - Verify `GPy/examples/state_space.py` and run the full test suite.

2. **Phase 2 — Modularize `state_space_main.py`**:
   - Create `GPy/inference/state_space/` with `discretize.py`, `kalman.py`, `smoother.py`, and `gradients.py`.
   - Keep `GPy/models/state_space_main.py` as a compatibility shim re-exporting public symbols.
   - Verify exact numerical equivalence with `GPRegression` across all `sde_*` kernels and compositions.

3. **Phase 3 — `InferenceMethod` Integration and Non-Gaussian Likelihoods**:
   - Implement `StateSpacePosterior` and `StateSpaceExactInference`.
   - Wire `GPy.models.StateSpace` to accept arbitrary GPy `Likelihood` objects and select exact or iterated Kalman smoothing.
   - Implement `StateSpaceIteratedInference` (Laplace / EP / VI via site-parameter Kalman smoothing) and verify against GPy's dense `Laplace` and `EP` inference on 1D non-Gaussian problems.

4. **Phase 4 (1.20 series & JAX/PyTorch) — Pytree Migration, Autodiff, Parallel Scan, and Spatiotemporal Extensions**:
   - Port `StateSpace` and `sde_*` kernels to the CIP-0017 pytree parameter layer on `main` (1.20).
   - Enable JAX and PyTorch array execution and autodiff through `GPy/inference/state_space/`.
   - Add associative-scan parallel filtering/smoothing and separable spatiotemporal / multi-output SDE representations.

## Backward Compatibility

- **Public API preserved:** `GPy.models.StateSpace` and all `GPy.kern.sde_*` kernels retain their existing constructors, methods (`predict`, `predict_quantiles`, `optimize`, `log_likelihood`), and numerical behaviour.
- **`use_cython` parameter:** Kept as an accepted keyword argument on `StateSpace.__init__` with a `DeprecationWarning` when `use_cython=True`, rather than breaking callers immediately.
- **Removed dead code:** `GPy/models/state_space.py` was never exported in `GPy/models/__init__.py`, so removing it does not affect the public API. `GPy/models/state_space_main.py` remains importable as a re-export shim during Phase 2.

## Testing Strategy

- **Existing parity tests:** All 18 tests in `test_state_space_main.py` and `test_gpy_kernels_state_space.py` must pass at every phase, confirming agreement with `GPRegression` on log marginal likelihood, analytical gradients (`checkgrad`), predictive means/variances, and quantiles.
- **Unit tests per submodule (Phase 2):** Add focused unit tests for discretization, SVD-stabilized Kalman updates, RTS smoothing, and gradient propagation on edge cases (non-uniform time steps, duplicate/close timestamps, ill-conditioned covariances).
- **Non-Gaussian parity tests (Phase 3):** Compare `StateSpace` with `Bernoulli` and `Poisson` likelihoods against dense `GPy.models.GPClassification` / `GPy.core.GP` with `Laplace` and `EP` inference on small 1D datasets.

## Related Requirements

This CIP aligns with:
- **REQ-0001** (GPy1 scripts continue to work under the successor)
- **REQ-0003** (deprecations visible on the 1.16 line before removal in 1.20)

It builds on:
- **CIP-000E** (pure-Python package, removal of `state_space_cython`)
- **CIP-0010** (GPy2 readiness and 1.16 → 1.20 deprecation contract)
- **CIP-0012** (numerical stability fixes in `state_space_main.py`)
- **CIP-0017** (pytree parameter layer removing `paramz` on `main` / 1.20)

## Implementation Status

- [ ] Phase 1 (1.16): Cleanup dead files/scaffolding and enable `test_state_space_main.py` in CI
- [ ] Phase 2 (1.16): Modularize `state_space_main.py` into pure-functional `GPy/inference/state_space/`
- [ ] Phase 3 (1.16): `InferenceMethod` integration and non-Gaussian iterated Kalman smoothing
- [ ] Phase 4 (1.20): Pytree migration (CIP-0017), JAX/PyTorch autodiff & parallel scan, and spatiotemporal/multi-output extensions

## References

- `GPy/models/state_space_model.py`, `GPy/models/state_space_main.py`, `GPy/models/state_space.py`
- `GPy/kern/src/sde_*.py`
- `GPy/testing/test_gpy_kernels_state_space.py`, `GPy/testing/state_space_main_tests.py`
- Särkkä, S., Solin, A., & Hartikainen, J. (2013). *Spatiotemporal learning via infinite-dimensional Bayesian filtering and smoothing*. IEEE Signal Processing Magazine, 30(4), 51–61.
- Särkkä, S., & García-Fernández, Á. F. (2021). *Temporal parallelization of Bayesian smoothers*. IEEE Transactions on Automatic Control, 66(1), 299–306.
- Wilkinson, W. J., Särkkä, S., & Solin, A. (2023). *Bayes-Newton methods for approximate Bayesian inference with PSD guarantees*. Journal of Machine Learning Research, 24(83), 1–50.
