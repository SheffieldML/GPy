---
id: "2026-12-21_cip001F-deprecation-audit"
title: "CIP-001F — audit that every 1.20 deprecation warns and nothing deprecated was removed"
status: "Completed"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-22"
category: "infrastructure"
related_cips: ["001F", "0010", "0017"]
owner: "Neil Lawrence"
dependencies: ["2026-12-21_cip001F-paramz-module-warnings", "2026-11-13_cip000D-deprecate-lfm1"]
tags:
- backlog
- deprecation
- release-1.20
---

# Task: Deprecation audit for 1.20

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

1.20 is the first release in which the CIP-0010 deprecations are visible.
REQ-0003 requires that they warn and that nothing only-deprecated is removed
before GPy2.

## Acceptance Criteria

- [x] Every `DEPRECATIONS.md` row has a test that the warning fires once from user code
- [x] `API_INVENTORY.txt` diff between `v1.16.1` and `main` reviewed: every removed public name is either dead code under the REQ-0003 exception (recorded) or restored with a warning
- [x] `PARAMZ_INVENTORY.txt` public subset all covered by a warning
- [x] `LFM1` and the paramz module entries present (dependencies)

## Related

- CIP: 001F, 0010, 0017
- Files: `DEPRECATIONS.md`, `GPy/util/deprecation.py`, `API_INVENTORY.txt`, `PARAMZ_INVENTORY.txt`

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.

### 2026-12-22

Audit run on branch `cip001F-deprecation-audit` (v1.16.1 tree extracted with `git archive`, main's `scripts/api_inventory.py` run on both, plus an AST diff of every public top-level name).

Findings:

- **Warning coverage.** Every `DEPRECATIONS.md` row has a `TRIGGERS` entry in `test_deprecation_helper.py` that checks the warning fires once from user code. The audit found one silent no-op and added a row: `StateSpace(use_cython=True)` (the argument was ignored after the Cython removal). It now warns, with a trigger and a `DEPRECATIONS.md` row.
- **Removed public names.** None was removed that is only deprecated. The names that disappeared from the inventory are all dead code under the REQ-0003 exception: the five compiled modules (`choleskies_cython`, `linalg_cython`, `stationary_cython`, `coregionalize_cython`, `state_space_cython`; CIP-000E Phase 2); `GPy.core.parameterization.priors.warn_deprecated` (an accidental re-export of `warnings`' helper, not part of the prior API); `VerboseOptimization.print_status` (an internal callback); and the unused `mlp.four_over_tau` and `erf` constants.
- **Signatures.** `constrain_*`, `fix`, `set_prior` and related methods now take `*args, **kwargs` where 1.16.1 spelled out `warning` and `trigger_parent`. Both keywords are still accepted; `test_cip001F_deprecation_audit.py` pins this.
- **paramz.** The public subset of `PARAMZ_INVENTORY.txt` is covered by the CIP-0017 module warnings (dependency task); `PARAMZ_INVENTORY.txt` regenerated for the line shifts.
- **Undocumented changes found.** The CHANGELOG had no entry for the Cython removal or for the EP default `max_iters` change (`np.inf` to 200, plus a non-convergence `UserWarning`). Both are now recorded under `Unreleased`, and both belong in the 1.20 release notes (see `2026-12-21_cip001F-release-notes-migration`).

Left as is: the `[cython] working` setting in `defaults.cfg` is accepted and ignored without a warning, because nothing in the package reads it.

### 2026-12-22 (later)

Merged in #1410 (squash `754e6efc`). The Windows CI jobs failed once because the new test read source files with the default cp1252 encoding; fixed by reading UTF-8. Task Completed.
