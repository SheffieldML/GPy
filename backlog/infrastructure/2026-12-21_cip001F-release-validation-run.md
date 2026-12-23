---
id: "2026-12-21_cip001F-release-validation-run"
title: "CIP-001F — saved-model fixtures, downstream live run and idiom diff for 1.20"
status: "In Progress"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-22"
category: "infrastructure"
related_cips: ["001F", "001D"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- release-validation
- release-1.20
---

# Task: Release validation run for 1.20

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Finish the open CIP-001D items and use the suite to classify every
difference between 1.16.1 and `main` before rc1, then repeat on rc1 and rc2.

## Acceptance Criteria

- [x] Saved-model fixtures generated for 1.13.2, 1.14.2, 1.15.0 and 1.16.1; all load on `main` via `GPy.load` and `pickle` (pickle path expected to warn once the paramz module warning lands)
- [x] First live downstream run from `packages.toml`, Emukit first
- [x] Idiom corpus 1.16.1 vs `main`: each difference listed as an intended 1.20 change (feeds release notes) or filed as an rc1-blocking bug
- [ ] Same run on rc1 and rc2; results noted in CIP-001D
- [x] CIP-001D implementation status updated

## Related

- CIP: 001F, 001D
- Code: `release_validation/`

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.

### 2026-12-22

First full run, 1.16.1 against `main` (commit `4f836540`, GPy 1.20.0.dev0).

**Persistence.** Fixtures exist for 1.13.2, 1.14.2, 1.15.0 and 1.16.1 (the first three
were already committed; 1.16.1 is new). Every fixture loads on `main` via `pickle`,
`GPy.load` and JSON, and `GPy.load` raises no paramz warning. Not regressions, and
recorded as known cases in `test_load_saved.py`: two JSON limitations that also occur
under the writing release (a heteroscedastic round-trip, and WarpedGP JSON written by
1.14 or earlier) and three `SparseGPClassification` pickle prediction drifts. The 1.16.1
idiom baselines are committed alongside.

**Idioms.** 1.16.1 against `main`: 0 regressions, 0 changed values. The only differences
are the intended deprecation `FutureWarning`s. The corpus does not exercise the other
behaviour changes (`unconstrain*` refresh, `messages=True`, `NegativeExponent`, MCMC
priors), so a clean idiom run says nothing about them.

**Downstream, Emukit** (`d5fa0fd`): baseline 439 passed, candidate 433 passed, **6 new
failures**, all from the MCMC-requires-priors change. Emukit's
`generate_hyperparameters_samples` builds `HMC(self.model)` without priors, so every
integrated acquisition (`integrated_expected_improvement`,
`integrated_probability_of_improvement`) and local penalization raises `ValueError`.
Setting priors on the GPy model before wrapping it fixes it (checked). This is the
intended 1.20 behaviour and is documented in the CHANGELOG and migration guide, with
Emukit named. It is not filed as a blocker, but see the decision below.

**Runner fixes made on the way.** The first run reported "0 new failures" without
installing anything. Fixed in `run_downstream.py`: shell quoting of install commands,
install failures now raise, the baseline GPy is re-pinned after the package install,
a baseline with zero passes is an error rather than a clean result, `-q` in a package's
test command no longer cancels the runner's `-v`, and an errored package exits 2.
`packages.toml` for Emukit now installs `mock` (its `[test]` extra omits it) and runs
`tests` only (the notebook tests need Jupyter). Regression tests in
`release_validation/test_downstream_runner.py`.

**Outcome of the Emukit failures.** They are the designed result of CIP-001B: 1.16 warns
and continues, 1.20 raises. 1.16.1 emits the `FutureWarning` (checked 2026-12-23), so Emukit
has had a warning window on the 1.16 line. No behaviour change is proposed. Emukit needs a
release that sets priors, or a user-side workaround (documented in the migration guide).

The remaining packages in `packages.toml` have not been run. The rc1 and rc2 repeats
are still to do.
