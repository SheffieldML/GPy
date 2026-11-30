---
id: "2026-11-30_cip0016-phase5-explicit-rng"
title: "CIP-0016 Phase 5 — explicit rng across initialisation, restarts and sampling"
status: "In Progress"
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

- [ ] `GPy/util/rng.py` provides `as_rng(rng=None)` supporting `None`, `np.random.Generator`, `np.random.RandomState`, and integer seeds, with a clear `TypeError` for invalid inputs.
- [ ] Phase 5a: `Prior.rvs`, `randomize`, `optimize_restarts`, and `GP.posterior_samples_f` / `posterior_samples` accept `rng=None`, are reproducible with a fixed `Generator` or integer seed, and do not mutate global `np.random` state when an explicit `rng` is passed.
- [ ] Phase 5b: `Likelihood.samples` and subclasses accept `rng=None` and `GP.posterior_samples` forwards `rng`.
- [ ] Phase 5c: Remaining non-test `np.random.*` call sites accept `rng=None`.
- [ ] Default behaviour (`rng=None`) is unchanged; full `GPy/testing` suite, `ruff`, `api_inventory`, and `paramz_inventory` pass.

## Related

- CIP: 0016
- Preceded by: `2026-11-30_cip0016-phase4-likelihoods-inference`

## Progress Updates

### 2026-11-30
Task created with In Progress status; starting Phase 5a on branch `cip0016-phase5a-rng-core`.
