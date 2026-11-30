---
id: "2026-11-30_remove-laplace-block"
title: "Remove the unused LaplaceBlock class (dead code, no deprecation window)"
status: "Proposed"
priority: "Low"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "infrastructure"
related_cips: ["0019"]
owner: "Neil Lawrence"
dependencies: ["2026-11-30_block-laplace-inference"]
tags:
- backlog
- laplace
- cleanup
- removal
---

# Task: Remove the unused `LaplaceBlock` class

## Description

`LaplaceBlock` (`GPy/inference/latent_function_inference/laplace.py`, about line 449) is exported from `GPy/inference/latent_function_inference/__init__.py`, but nothing in GPy uses it, and no test covers it. It cannot run: constructing a `GP` with it and a scalar likelihood (for example Bernoulli) fails with `ValueError: All dimensions of input must be of equal length`, from `np.diag_indices_from` applied to the N×1 matrix W.

Because the class has never worked for any scalar likelihood, it falls under the dead-code exception in REQ-0003 ("dead code that cannot run may still be removed with a CHANGELOG entry"). It therefore does not need a deprecation window. An earlier draft of this task proposed a deprecation first; that was incorrect for code that never ran.

The removal happens in the same pull request as the block Laplace from `2026-11-30_block-laplace-inference`, so that the replacement and the removal are reviewed together. Scope is set by CIP-0019.

## Acceptance Criteria

- [ ] `LaplaceBlock` is removed from `laplace.py` and from the export in `latent_function_inference/__init__.py`.
- [ ] A grep over `GPy/`, `docs/` and `notebooks/` finds no remaining references to `LaplaceBlock`.
- [ ] `CHANGELOG` (or the release notes file in use) has an entry that names the removal and states that the class could not run.
- [ ] `API_INVENTORY.txt` and `PARAMZ_INVENTORY.txt` are regenerated (`scripts/api_inventory.py --write`, `scripts/paramz_inventory.py --write`) and `scripts/ops_audit.py --check` passes.

## Implementation Notes

- Do not repair `LaplaceBlock` in place. The clip, the einsum and the FIXME are symptoms of a design that does not match the GPc reference.
- Check with the community (CIP-0019, open question 7) before merging, in case anyone depends on the import succeeding.

## Related

- CIP: 0019
- Replacement: `2026-11-30_block-laplace-inference`
- Motivating review: `2026-11-30_softmax-multiclass-likelihood`

## Progress Updates

### 2026-11-30
Task created with Proposed status after reviewing `LaplaceBlock` against the GPc block Laplace (`CLaplaceInference::runBlock`). Replaces the earlier `2026-11-30_deprecate-laplace-block` draft, which proposed a deprecation window; REQ-0003's dead-code exception applies, so removal goes straight into the block Laplace change.
