---
id: 2026-11-30_cip0016-phase4-likelihoods-inference
title: "CIP-0016 Phase 4 — likelihoods and inference as pure functions"
status: Proposed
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

## Next step

Slice 4a (Gaussian moments and link ops), on branch `cip0016-phase4a-gaussian-ops`.

## Related

- CIP: `cip/cip0016.md` (Phase 4)
- Previous: `backlog/infrastructure/2026-11-30_cip0016-phase3-kernel-families.md`
- Phase 1 decision gate: `cip/cip0016/notes/phase1-sparse-probe.md`
