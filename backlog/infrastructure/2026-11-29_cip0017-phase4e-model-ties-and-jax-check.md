---
id: 2026-11-29_cip0017-phase4e-model-ties-and-jax-check
title: "CIP-0017 Phase 4e: model-level tie_to and JAX gradient check on the tree"
status: Completed
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
dependencies:
- 2026-11-29_cip0017-phase4d-messages-callback
owner: Neil Lawrence
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4e: model-level tie_to and JAX gradient check on the tree

## Description

Expose `tie_to`, `untie`, `fix` and `unfix` on models, delegating to the held tree (ties exist on the tree since Phase 3b). Check `jax.grad` of the log likelihood with respect to the tree against the hand gradients for the exact and sparse VarDTC models, gated on JAX being installed as in CIP-0016.

## Acceptance Criteria

- [x] A tied model optimises with one optimiser entry per group
- [x] `jax.grad` matches the hand gradients for the exact and sparse models (skipped without JAX)
- [x] CIP-0002 model-level request met; the tree-level closure in Phase 3b already recorded

## Implementation Notes

Ties on the tree: Phase 3b. Stated acceptance for the JAX check: CIP-0017 Phase 4 acceptance.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 Phase 4 was split into tasks 4a to 4e.

Implemented:

- The tree's `values=` threading (`unflatten`, `log_prior`, `log_prior_gradient`) reads live values, so a held tree serves every optimiser call.
- Ties are stored on the root and survive rebuilds of the held tree. The root's optimiser getter and setter, `log_prior`, `_log_prior_gradients` and the gradient transform go through the tree when ties exist. Untied models keep the paramz path.
- `Model.tie_to`, `untie`, `fix(name)` and `unfix(name)` (group-wide, optional `indices`). `fix()` with no name is unchanged.
- Refused: unlinking a tied component. Shape mismatches and unknown names raise.
- Saving: `to_dict` writes a `tied_parameters` map (member to owner, full names) only when ties exist, so untied dictionaries are unchanged. `Model.from_dict` pops the map before construction and re-applies each tie after it. Round-trip tests cover exact and sparse models.
- Found while testing saves: `to_dict` does not save fixed flags. An untied sparse model with `inducing_inputs` fixed reloads with its inducing inputs free. This predates ties and is not fixed here.
- Tests: `GPy/testing/test_cip0017_model_ties.py` (NumPy only), and `GPy/testing/test_cip0017_jax_tree.py` (JAX, skipped without it). The JAX test passes at strict tolerance for the sparse model. For the exact model it uses looser tolerances (value 1e-7, gradient 1e-6 relative). The exact inference in GPy differs from a plain Cholesky formula by about 5e-7 in the value and 2e-8 in the gradient, so these bounds are GPy's numerics, not the tree.

Found while probing: a prior on a tied group was counted twice by paramz's `log_prior`, which sums the model's own prior index. The tree path counts it once.

Verified: the full suite passes in check mode (`GPY_CHECK_PARAMETER_TREE=1`): 806 passed and 24 skipped of 830. The JAX tests ran with JAX installed in the project venv.
