---
id: "2026-11-30_softmax-multiclass-likelihood"
title: "Add a softmax (multinomial) likelihood for K-class classification"
status: "Proposed"
priority: "Medium"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "features"
related_cips: ["0019"]
owner: "Neil Lawrence"
dependencies: ["2026-11-30_block-laplace-inference"]
tags:
- backlog
- likelihood
- multiclass
- softmax
- laplace
---

# Task: Add a softmax (multinomial) likelihood for K-class classification

## Description

GPy has no multi-class likelihood. Every likelihood in `GPy/likelihoods/` is scalar (one latent per datum), and `MultioutputLikelihood` / `MixedNoise` treat outputs independently. The only softmax in the codebase is the squashing helper in `GPy/util/squashers.py`. As a result GPy cannot fit a K-class classifier with a proper categorical likelihood.

GPc has this already. CIP-003E (`cip/cip003E.md` in the GPc repository, status Accepted) adds `CSoftmaxNoise` with block size K, a point Hessian diag(pi) - pi pi^T, and class probabilities from one predictive path. Its Python facade exposes `gpc.likelihoods.Softmax`. Use it as the reference for conventions and tests.

Add a `Softmax(K)` likelihood to GPy:

- Targets are N x K one-hot. Integer labels are converted at the boundary (loader or constructor), not inside inference.
- Latent f is N x K. For datum i, log p(y_i | f_i) = f_{i, c_i} - logsumexp(f_i), where c_i is the observed class.
- Gradient: d log p / d f_i = delta_{c_i} - pi_i, with pi_i = softmax(f_i).
- Negative Hessian per datum: W_i = diag(pi_i) - pi_i pi_i^T. This is positive semidefinite, so the Laplace path stays on the positive-definite branch.
- Expected log-likelihood under Gaussian marginals: Monte Carlo with fixed seeds per call, so finite differences are meaningful. Gauss-Hermite is only practical for small K.
- Predictive class probabilities through a `predict_proba(mu, var)`-style method, which Laplace can call.

Scope the first version to Laplace inference. EP, variational and other engines must refuse the likelihood with an error naming both the likelihood and the engine, instead of silently treating it as scalar. Block-EP is a separate question and is out of scope here.

## Acceptance Criteria

- [ ] `Softmax(K)` exists in `GPy/likelihoods/`, with `logpdf`, `dlogpdf_df` (N x K), a block Hessian per datum, and predictive probabilities.
- [ ] For K = 2, log-likelihood and gradients agree with the logistic link (`Bernoulli` with a logit link, or a direct formula). Probabilities sum to one per row.
- [ ] Gradients with respect to f and the Hessian pass finite-difference checks.
- [ ] Laplace on a 3-class toy problem with a shared kernel gives predictive probabilities that match the GPc `runBlock` output on the same K, Y and kernel (see `2026-11-30_block-laplace-inference`).
- [ ] EP and variational inference refuse `Softmax` with a clear error, and a test checks this.
- [ ] Documented in the likelihood docstring and the tutorial list, with a short example.

## Implementation Notes

- Depends on a block-capable Laplace inference (`2026-11-30_block-laplace-inference`). Do not try to fit this into the scalar `Laplace.inference`, which assumes W is N x 1.
- Consider a small capability declaration on `Likelihood` (for example a `block_size` attribute, default 1, and a set of supported engines), so that unsupported engines fail loudly. This matches the GPc design.
- Repeat the GPc numerical checks: fixed-draw gradients, point derivatives, Laplace stationarity.
- Before making this Ready, write a short CIP in `cip/` for the likelihood contract change. It touches the `Likelihood` base class, and the backlog rules say tasks should follow an accepted CIP.

## Related

- Depends on: `2026-11-30_block-laplace-inference`
- Replaces the unused `LaplaceBlock`: `2026-11-30_remove-laplace-block`
- Reference: GPc `cip/cip003E.md`, GPc `CSoftmaxNoise`, GPc `python/gpc/likelihoods.py` (`Softmax`)

## Progress Updates

### 2026-11-30
Task created with Proposed status. The gap was found while reviewing `LaplaceBlock`, which has no callers and no tests, against the GPc block Laplace implementation.
