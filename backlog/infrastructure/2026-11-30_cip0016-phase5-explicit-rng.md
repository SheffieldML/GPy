---
id: "2026-11-30_cip0016-phase5-explicit-rng"
title: "CIP-0016 Phase 5 — explicit rng across initialisation, restarts and sampling"
status: "Completed"
priority: "Medium"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "infrastructure"
related_cips: ["0016"]
owner: "Neil Lawrence"
dependencies: ["2026-11-30_cip0016-phase4-likelihoods-inference"]
tags:
- backlog
- cip0016
- jax
- rng
---

# Task: CIP-0016 Phase 5 — explicit `rng` across initialisation, restarts and sampling

## Description

CIP-0016 Phase 5 threads an optional `rng=None` argument across GPy's non-test randomness call sites (initialisation, restarts, and sampling) so that stochastic paths can be made reproducible and explicit without relying on global `np.random` state.

When `rng is None`, every function preserves current behaviour (falling back to global `np.random`), so existing scripts and tests that call `np.random.seed(...)` continue to work identically. When `rng` is a `numpy.random.Generator`, `numpy.random.RandomState`, or integer seed, draws come from that generator.

## Slices

- **Phase 5a — Helper + core / priors / restarts / posterior sampling**:
  - Add `GPy/util/rng.py` with `as_rng(rng=None)`.
  - Thread `rng=None` through `Prior.rvs`, `Parameterized.randomize` (`GPy/core/__init__.py` and `_paramz/core/parameter_core.py`), `Model.optimize_restarts`, and `GP.posterior_samples_f` / `GP.posterior_samples`.
- **Phase 5b — Likelihoods sampling**:
  - Thread `rng=None` through `Likelihood.samples` and subclasses (`Gaussian`, `Bernoulli`, `Poisson`, `Binomial`, `Exponential`, `Gamma`, `LogLogistic`, `MixedNoise`, `Skewed`), and wire `GP.posterior_samples` to pass `rng` through.
- **Phase 5c — Inference, models, kernels, mappings, util**:
  - Thread `rng=None` through `EP` / `EPDTC` (random sweep order), MCMC (`hmc.py`, `samplers.py`), `stochastics.py`, `util/initialization.py`, and model/kernel/mapping initialisation call sites.

## Acceptance Criteria

- [x] `GPy/util/rng.py` provides `as_rng(rng=None)` supporting `None`, `np.random.Generator`, `np.random.RandomState`, and integer seeds, with a clear `TypeError` for invalid inputs.
- [x] Phase 5a (merged in #1374): `Prior.rvs`, `randomize`, `optimize_restarts`, and `GP.posterior_samples_f` / `posterior_samples` accept `rng=None`, are reproducible with a fixed `Generator` or integer seed, and do not mutate global `np.random` state when an explicit `rng` is passed.
- [x] Phase 5b (merged in #1375): `Likelihood.samples` and subclasses accept `rng=None` and `GP.posterior_samples` forwards `rng`.
- [x] Phase 5c: Remaining non-test `np.random.*` call sites accept `rng=None`.
- [x] Default behaviour (`rng=None`) is unchanged; full `GPy/testing` suite, `ruff`, `api_inventory`, and `paramz_inventory` pass.

## Related

- CIP: 0016
- Preceded by: `2026-11-30_cip0016-phase4-likelihoods-inference`

## Progress Updates

### 2026-11-30
Task created with In Progress status; starting Phase 5a on branch `cip0016-phase5a-rng-core`.

### 2026-11-30 (Phase 5c)
Phases 5a (#1374) and 5b (#1375) are merged. Phase 5c is implemented in #1376 (branch `cip0016-phase5c-rng-rest`):
- `GPy/inference/mcmc/hmc.py` and `samplers.py`: `rng=None` on `HMC`, `HMC_shortcut`, `Metropolis_Hastings`; sampler streams are normalised once and held on the instance.
- `GPy/inference/latent_function_inference/expectation_propagation.py`: `EPBase` gains `rng=None` for the random sweep order.
- `GPy/inference/optimization/stochastics.py`: `SparseGPStochastics(rng=None)`.
- `GPy/inference/latent_function_inference/inferenceX.py`, `GPy/core/gp.py`: `infer_newX(..., rng=None)`.
- `GPy/util/initialization.py` (`initialize_latent`), `GPy/models/*` (BGPLVM, SS-GPLVM, SS-MRD, sparse GPLVM, TP regression, etc.), `GPy/kern/src/basis_funcs.py`: `rng=None` threaded through initialisation and sampling.
- New test module `GPy/testing/test_cip0016_phase5c_rng.py` (8 tests).

Default (`rng=None`) draws are identical to HEAD for a fixed global seed (checked for the covered cases).

Deliberately not threaded: `verbose_optimization.py`, vendored `_paramz/model.py`, `GPy/models/state_space.py` (not importable on HEAD; dead code), datasets, plotting, examples and `__main__` demos. Minibatch models do not yet forward `rng` into `SparseGPStochastics`.

Full `GPy/testing` run: 1156 passed, 23 skipped, 1 deselected (`test_cython.py::test_state_space_cython_removed`, environmental). The paramz snapshot was regenerated for line shifts from this phase.

Phase 5 is complete: 5a (#1374), 5b (#1375) and 5c (#1376) are merged. Status set to Completed as part of the CIP-0016 closeout (`cip/cip0016/notes/closeout-barrier-report.md`).
