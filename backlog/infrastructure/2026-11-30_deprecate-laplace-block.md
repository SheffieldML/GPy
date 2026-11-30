---
id: "2026-11-30_deprecate-laplace-block"
title: "Deprecate and then remove the unused LaplaceBlock class"
status: "Proposed"
priority: "Low"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "infrastructure"
related_cips: []
owner: "Neil Lawrence"
dependencies: ["2026-11-30_block-laplace-inference"]
tags:
- backlog
- laplace
- cleanup
- deprecation
---

# Task: Deprecate and then remove the unused `LaplaceBlock` class

## Description

`LaplaceBlock` (`GPy/inference/latent_function_inference/laplace.py`, about line 449) is exported from `GPy/inference/latent_function_inference/__init__.py`, but nothing in GPy uses it, and no test covers it. It is a copy of the old scalar Laplace with a dense-W sketch. It has known problems:

- It clips only the diagonal of W to 1e-6. That is the same clip the scalar `Laplace` no longer uses, after the negative-curvature fix.
- `dL_dfhat` uses an `einsum` that expects a 3-D `dW_df`. No GPy likelihood supplies one.
- The `log_B_det` line has an open FIXME, and it uses `sign * logdetB`.

It is public API, so it should be deprecated before it is removed. The real multi-latent Laplace is tracked in `2026-11-30_block-laplace-inference`.

## Acceptance Criteria

- [ ] Constructing `LaplaceBlock` emits a `DeprecationWarning` that points to the replacement (the block Laplace from `2026-11-30_block-laplace-inference`, once it exists; until then, say that the class has no working implementation).
- [ ] A grep over `GPy/`, `docs/` and `notebooks/` finds no non-deprecated references to `LaplaceBlock`.
- [ ] `LaplaceBlock` is removed in the next minor release after the deprecation, with a changelog entry.
- [ ] `API_INVENTORY.txt` and `PARAMZ_INVENTORY.txt` are regenerated (`scripts/api_inventory.py --write`, `scripts/paramz_inventory.py --write`) and `scripts/ops_audit.py --check` passes.

## Implementation Notes

- The deprecation can ship on its own, before the block Laplace is built. The removal should wait until the replacement exists, or until the owner decides the feature is not wanted.
- Do not repair `LaplaceBlock` in place. The clip, einsum and FIXME are all symptoms of a design that does not match the GPc reference.

## Related

- Replacement: `2026-11-30_block-laplace-inference`
- Motivating review: `2026-11-30_softmax-multiclass-likelihood`

## Progress Updates

### 2026-11-30
Task created with Proposed status after reviewing `LaplaceBlock` against the GPc block Laplace (`CLaplaceInference::runBlock`).
