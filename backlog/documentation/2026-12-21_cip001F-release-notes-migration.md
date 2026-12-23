---
id: "2026-12-21_cip001F-release-notes-migration"
title: "CIP-001F — 1.20.0 release notes and 1.16 to 1.20 migration guide"
status: "In Progress"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-23"
category: "documentation"
related_cips: ["001F", "0010"]
owner: "Neil Lawrence"
dependencies: ["2026-12-21_cip001F-release-validation-run"]
tags:
- backlog
- documentation
- release-1.20
---

# Task: 1.20.0 release notes and migration guide

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

The `Unreleased` CHANGELOG section is long and organised by CIP phase. Users
need a short account of what changes for them, and `docs/migration/` is a
skeleton.

## Acceptance Criteria

- [x] CHANGELOG 1.20.0 heading with three user-facing sections above the CIP entries: behaviour changes, deprecations (link `DEPRECATIONS.md`), new features
- [x] Behaviour changes include at least: LQ default and `stable` escape hatch; Cython removed; MCMC requires priors by default; bare `unconstrain*` refreshes `optimizer_array`; `optimize(messages=True)` no longer one row behind; `NegativeExponent` and `set_prior` fixes; paramz module warnings
- [ ] Every intended difference found by the release validation run appears in the notes
- [x] `docs/migration/README.md`, `saved-models.md`, `custom-kernels.md` filled in for 1.16 to 1.20, including the MCMC priors recipe
- [ ] Ready by rc1 (2027-01-25)

## Related

- CIP: 001F, 0010

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.

### 2026-12-22

Drafted on branch `cip001F-release-notes`. The CHANGELOG now has a `1.20.0 (unreleased)` heading with Behaviour changes, Deprecations and New features above the per-CIP entries (kept under "All changes"). `docs/migration/` gained the 1.16 to 1.20 upgrade table and the MCMC priors recipe (checked by running it), a section on files written by 1.16, and a section on what a 1.16 custom kernel sees in 1.20.

While drafting, three completed changes turned out to have no CHANGELOG entry and are now in the notes: the configurable jitter options (`ExactGaussianInference(jitter=)`, `VarDTC`/`FITC` `const_jitter`) and the paramz module warnings. The Cython removal and EP default were added in the deprecation audit.

Found while checking: the custom-kernels guide's own example (`GPy.core.Param`) emits a `FutureWarning` in 1.20 and there is no GPy 1 replacement. The guide now says so.

Still open: the criterion that every intended difference found by the release validation run appears in the notes (the run is the next job), and review before rc1. The task stays In Progress until then.

### 2026-12-23

Items found while verifying CIP-001E and CIP-001B, to settle before rc1:
- Add the CVE ID for the `from_dict` class-name `eval` (CIP-001E, issue #1397, credit Dilanka Kaushal Hewage) to the 1.20.0 notes and `CHANGELOG.md` once assigned; the reporter has requested it.
- `SECURITY.md` supports `1.16.x` and `main`; add `1.20.x` at release.
- Emukit's integrated acquisitions and local penalization fail under the 1.20 MCMC priors check (checked against Emukit 0.5.1). The CHANGELOG and migration guide say so; consider telling Emukit before rc1.
