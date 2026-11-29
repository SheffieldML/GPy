---
id: 2026-11-29_cip0017-phase4e-model-ties-and-jax-check
title: "CIP-0017 Phase 4e: model-level tie_to and JAX gradient check on the tree"
status: Ready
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

- [ ] A tied model optimises with one optimiser entry per group
- [ ] `jax.grad` matches the hand gradients for the exact and sparse models (skipped without JAX)
- [ ] CIP-0002 model-level request met; the tree-level closure in Phase 3b already recorded

## Implementation Notes

Ties on the tree: Phase 3b. Stated acceptance for the JAX check: CIP-0017 Phase 4 acceptance.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 Phase 4 was split into tasks 4a to 4e.
