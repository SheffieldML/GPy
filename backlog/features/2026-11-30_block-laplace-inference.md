---
id: "2026-11-30_block-laplace-inference"
title: "Implement a block Laplace inference for multi-latent likelihoods (replacing LaplaceBlock)"
status: "Proposed"
priority: "Medium"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "features"
related_cips: []
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- laplace
- inference
- multiclass
- numerics
---

# Task: Implement a block Laplace inference for multi-latent likelihoods

## Description

GPy's `Laplace` assumes one latent per datum: W is N x 1 and the matrix B = I + W^{1/2} K W^{1/2} is N x N. A K-class softmax needs K latents per datum, a block-diagonal negative Hessian with K x K blocks, and a stacked system of size N K. That is outside what `Laplace.inference` can express.

`LaplaceBlock` (`GPy/inference/latent_function_inference/laplace.py`, class at about line 449) was meant to cover this, but it is not a working implementation. It has no callers and no tests. It clips only the diagonal of W, and it expects a 3-D `dW_df` that no GPy likelihood provides. It is tracked for removal in `2026-11-30_deprecate-laplace-block`.

GPc already has a working version to follow. `CLaplaceInference::runBlock` in GPc (`CLaplaceInference.cpp`, around line 375) solves the stacked system with A = K_f^{-1} + W, using a block-diagonal W from `pointDerivsBlock`. Its CIP-003E phase 5 is complete. GPc's block solve is dense and costs O((N K)^3). The CIP states that it is not Rasmussen & Williams Algorithm 3.4.

Implement a block-capable Laplace in GPy, with a clear interface for likelihoods that supply a block Hessian per datum (an N x K x K array) and block gradients (N x K). Newton iteration, line search and the final mode computations should follow the scalar `Laplace` after the negative-curvature fix (exact Newton direction first, with a clipped fallback only if the exact step does not ascend).

Steps:

1. Start with the dense stacked solve, to match GPc `runBlock`. Then add a more scalable route later, if needed: a blockwise symmetric square root of W with a Rasmussen & Williams Algorithm 3.4 structure. For softmax, W is positive semidefinite, so that route is available.
2. Prior covariance: the default is one shared kernel for all K latents, so the prior is block-diagonal with K copies of K. Allow a separate kernel per latent later.
3. Log marginal, mode, predictive mean and variance, and dL/dK (explicit and implicit terms), all for the block case.

## Acceptance Criteria

- [ ] A block-capable Laplace exists, usable from `GP` with a likelihood that declares block size K > 1.
- [ ] With block size 1, results match the scalar `Laplace` to 1e-10 for Bernoulli and Poisson (the log-concave path must not change).
- [ ] `checkgrad` passes for a block likelihood (kernel and likelihood hyperparameters, where present).
- [ ] Mode stationarity: the residual of the block first-order condition is below 1e-5 at convergence.
- [ ] For a shared kernel and the same Y, K and kernel hyperparameters, the log marginal, mode and predictive probabilities agree with GPc `runBlock` for softmax (the Laplace mode is deterministic for softmax, so this can be an exact comparison).
- [ ] `LaplaceBlock` is no longer the only route to multi-latent Laplace. Its removal is tracked separately in `2026-11-30_deprecate-laplace-block`.

## Implementation Notes

- The scalar `Laplace` must stay bit-identical for all log-concave likelihoods. Keep the block code path separate, rather than generalising the scalar one in place.
- Matching GPc is valuable here, because it gives a second implementation of the same mathematics. Keep a fixture (N, K, Y, kernel hyperparameters, and expected LML and mode) in `GPy/testing/` so the cross-check does not depend on GPc being installed.
- Use `scipy.linalg` with explicit symmetrisation. Check the positive-definite assumption on the stacked A, and raise a clear error if it fails.
- Before making this Ready, write a short CIP in `cip/`. This is a new inference path, and the backlog rules say tasks should follow an accepted CIP.

## Related

- Enables: `2026-11-30_softmax-multiclass-likelihood`
- Replaces: `LaplaceBlock` (see `2026-11-30_deprecate-laplace-block`)
- Prior fix on the scalar path: `fix/laplace-negative-w` (negative curvature handling, PR #1371)
- Reference: GPc `cip/cip003E.md` (phase 5), GPc `CLaplaceInference::runBlock`; Rasmussen & Williams (2006), Algorithm 3.4

## Progress Updates

### 2026-11-30
Task created with Proposed status. The GPc block Laplace is the reference implementation. `LaplaceBlock` in GPy is not a usable starting point.
