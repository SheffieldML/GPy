---
author: "Neil Lawrence"
created: "2026-12-08"
id: "001D"
last_updated: "2026-12-08"
status: "In Progress"
compressed: false
related_requirements: ["0001", "0002"]
related_cips: ["0008", "000A", "0010", "0011", "0013", "001B"]
tags:
- cip
- testing
- release
- compatibility
- downstream
- release-1.16
title: "Release validation suite: harvested usage idioms, downstream suites and saved-model loading, run before releases"
---

# CIP-001D: Release validation suite — harvested usage idioms, downstream suites and saved-model loading, run before releases

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work
- [x] In Progress - Actively being implemented
- [ ] Implemented - Work complete, awaiting verification
- [ ] Closed - Verified and complete
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Add a top-level `release_validation/` suite, separate from `GPy/testing`
(unit tests) and `numerical_stability/` (CIP-0011). It answers one question
before each release: **does code that people actually write against GPy
still behave as it did under the last release?**

It has four parts:

1. **Usage idioms** — short, self-contained scripts for the patterns that
   public code uses most, chosen from a GitHub survey (below). Each
   script runs under the candidate and its outputs are compared with
   recorded outputs from the baseline release (1.15.0 for the 1.16 line).
2. **Downstream suites** — the test suites of packages that depend on GPy
   (Emukit, PyDeepGP, GPyOpt, SafeOpt, Summit, ART, Orion, …), each run
   against both the baseline and the candidate. Only failures that are new
   under the candidate count.
3. **Saved-model loading** — models saved with pickle, `save_model` and
   `to_dict` under 1.13, 1.14 and 1.15, committed as fixtures; the
   candidate must load them and predict the same values.
4. **Notebooks** — GPy's tutorials and the main downstream notebook
   collections, run with `nbmake`.

It is too slow and too dependent on third parties to run on every pull
request. It runs by hand (`workflow_dispatch`), on pushes to `release/**`
and `v*rc*` tags, and monthly so that it does not rot between releases.
It is a required check before the `release: published` deploy (CIP-0008).

The first application is the **1.16.0 release**: the release line is
meant to be compatible with 1.15 (CIP-0013), and 1.16 carries the most
invasive internal change GPy has made in years (CIP-000F Stage 3, which
replaced `Cache_this`/`ObsAr` with a version-counter cache).

## Motivation

- **The unit tests check what we thought to check.** CIP-001B is the
  example: GPy's own MCMC tests passed on 1.16.0rc2, while Emukit's suite
  failed in eight places, because Emukit used a pattern (priors on the
  kernel only, noise left free) that no GPy test exercised. A release-time
  run of downstream suites would have caught that before an rc went out.
- **The risky 1.16 changes fail silently.** A stale cache after the
  Stage 3 rewrite does not raise; it returns the previous answer. Unit
  tests that build a model, call one method and assert rarely mutate a
  model the way a Bayesian optimisation loop does (`set_XY`, parameter
  assignment, bulk writes to `param_array`, then predict).
- **The survey shows where users live.** Custom kernels and models are
  common: `link_parameter` appears in ~1,800 files, `update_gradients_full`
  in ~1,000 and `parameters_changed` in ~990. These all sit on the
  `paramz` routing that CIP-000F moved. `save_model` appears in ~1,200
  files and nothing tests that models saved by an older release still load.
- **The same corpus serves GPy2.** REQ-0001 asks that GPy1 scripts run
  under the successor's compatibility layer with at most an import change,
  and REQ-0002 that saved GPy1 models load. A recorded idiom corpus and a
  set of saved-model fixtures are exactly the evidence those requirements
  need. Building them now for 1.16 means they exist when GPy2 needs them.

## Detailed Description

### Name and placement

`release_validation/` at the repository root, next to
`numerical_stability/`. The name says when it runs and what it is for,
and does not clash with existing suites:

| Directory | Question it answers | When it runs |
|---|---|---|
| `GPy/testing/` | Does each unit behave as specified? | Every PR |
| `numerical_stability/` (CIP-0011) | Does GPy survive extreme inputs? | PRs touching numerics |
| `benchmarks/regression/` | Is it still fast enough? | By hand |
| `release_validation/` (this CIP) | Does real user code behave as under the last release? | Release branches, rc tags, monthly, by hand |

Being outside `GPy/testing` is what keeps it out of everyday runs and out
of the wheel; no marker is needed for that. Register a `release` marker
anyway for consistency with `numerical`.

```
release_validation/
  README.md              # what runs when; how to refresh baselines
  conftest.py            # --baseline, tolerance tiers, warnings-as-errors toggle
  compare.py             # two-install diff, reusing numerical_stability/compare.py
  idioms/
    test_idioms.py       # one test per idiom script
    scripts/             # the idiom scripts (one file each, runnable standalone)
    baselines/1.15.0/    # recorded outputs (JSON), committed
    PROVENANCE.md        # which survey hits motivated each idiom
  persistence/
    fixtures/1.13.2/ 1.14.2/ 1.15.0/   # saved models, committed
    make_fixtures.py     # run under an old release to regenerate
    test_load_saved.py
  downstream/
    packages.toml        # repo, pinned commit, install line, test command, tier
    run_downstream.py    # baseline-vs-candidate runner; reports new failures only
  notebooks/
    notebooks.toml       # which notebooks, from where, pinned
```

### Survey method and results (2026-12-08)

Supporting data is in [`cip/cip001D/survey/`](./cip001D/survey/).

**Reach.** GitHub code search finds ~25,700 Python files containing
`import GPy`. GitHub's "dependents" page and libraries.io both refused
automated access, so downstream packages were found by code-searching
`setup.py`, `pyproject.toml`, `requirements.txt` and `environment.yml`
files for GPy (389 candidate repositories), then shallow-cloning the
higher-profile ones and grepping for real imports and declared
dependencies. Search matches on substrings, so several large hits were
false positives (`debugpy`, `gpytorch`, a commented-out line).

**Downstream packages** — full table in
[`downstream_dependents.tsv`](./cip001D/survey/downstream_dependents.tsv).

| Tier | Packages | Use in this suite |
|---|---|---|
| 1 — active, GPy exercised by their tests | Emukit, PyDeepGP, ART (`gpy` extra), Orion (PB2 extra), Summit, mlai | Run full test suites |
| 2 — dormant but widely installed, tests exist | GPyOpt (archived, 942★, still a dependency of Summit, VerifAI, TransOPT, olympus), SafeOpt, openmodelica-microgrid-gym, VerifAI, GPy-ABCD | Run test suites; tolerate install problems that are theirs |
| 3 — import-only | GPclust, GPfates, hypermapper, TransOPT, sherpa, olympus, deepGPy | Mine for idioms; import smoke only |
| Notebooks | Emukit (18), GPyOpt (16), Summit (6), mlphysical (5), SafeOpt (4), GPclust (3), GeometricKernels (2), PyDeepGP (2) | `nbmake` |

Problems already visible from the survey, worth reporting upstream:
VerifAI declares `GPy ~= 1.9`, which excludes every release after 1.9.x;
TransOPT installs `GPy @ git+…@devel`, a branch that no longer exists;
GPy-ABCD pins `numpy==1.23.5`; Orion's PB2 extra is limited to
Python < 3.13.

**API-usage census** — counts of Python files on GitHub, full table in
[`gpy_api_census.tsv`](./cip001D/survey/gpy_api_census.tsv), queries in
[`census_queries.txt`](./cip001D/survey/census_queries.txt), re-runnable
with [`run_census.sh`](./cip001D/survey/run_census.sh). Counts include
vendored copies of GPy (which inflates internal names such as
`Y_metadata` and `to_dict`), and `term GPy` rows match both words
anywhere in a file. Use them to rank, not as exact numbers.

| Area | Most used (files) |
|---|---|
| Models | `GPRegression` 5,256 · `GPy.core.GP` 480 · `SparseGPRegression` 424 · `GPClassification` 236 · `BayesianGPLVM` 169 · `GPLVM` 141 · `GPCoregionalizedRegression` 132 · `SparseGPClassification` 127 · `WarpedGP` 99 |
| Kernels | `RBF` 5,864 · `Matern52` 735 · `White` 672 · `Bias` 551 · `Matern32` 527 · `Linear` 489 · `Kern` (subclassing) 427 · `Exponential` 221 · `StdPeriodic` 166 · `RatQuad` 124 · `Coregionalize` 117 |
| Extending GPy | `link_parameter` 1,782 · `gradients_X` 1,176 · `update_gradients_full` 996 · `parameters_changed` 989 · `checkgrad` 630 · `unlink_parameter` 234 |
| Fitting and parameters | `optimize_restarts` 912 · `set_prior` 669 · `set_XY` 662 · `.fix()` 539 · `param_array` 536 · `constrain_bounded` 470 · `constrain_fixed` 377 · `optimizer_array` 211 |
| Prediction | `log_likelihood` 2,704 · `normalizer` 1,572 · `mean_function` 1,034 · `predictive_gradients` 315 · `posterior_samples_f` 198 · `predict_quantiles` 195 |
| Saving | `save_model` 1,226 · `pickle` + `GPy.models` 396 · `GPy.load` 99 |
| Inference | `latent_function_inference` 667 · `likelihoods.Bernoulli` 256 · `priors.Gamma` 166 · `StudentT` 135 · `mcmc.HMC` 76 |

### Part 1 — Usage idioms

An idiom is a short standalone script for one pattern, with fixed data and
seeds, returning a dictionary of numbers. The harness records any
exception and every warning raised (except `ImportWarning`).

**Prototype.** [`cip/cip001D/idioms/idioms.py`](./cip001D/idioms/idioms.py)
holds 25 idioms in one file; the production suite splits them one per
file. [`compare_idioms.py`](./cip001D/idioms/compare_idioms.py) diffs two
result files and labels each idiom `same`, `CHANGED VALUES`,
`REGRESSION (now raises)`, `FIXED (raised before)` or
`both raise (pre-existing)`, and lists warnings that are new.

| Idiom | Pattern | Why (census / risk) |
|---|---|---|
| `basic_regression` | build, optimise, predict | `GPRegression` + `RBF` dominate |
| `inplace_X_mutation_cache` | `set_XY` to a subset and back, then log-likelihood | BO loops; Stage 3 cache |
| `param_assignment_then_predict` | `kern.lengthscale = …`, `[:] = …`, noise assignment, then predict | Stage 3 cache invalidation |
| `param_array_bulk_write_and_update` | `m[:] = …`, `param_array[:] = …` + `parameters_changed()`, `optimizer_array = …` | `param_array` 536, `optimizer_array` 211 |
| `custom_kernel_with_cache_this` | `Kern` subclass using `paramz.caching.Cache_this`, gradient check, change a parameter | `Kern` 427, `update_gradients_full` 996 |
| `custom_parameterized_model` | `GPy.core.Model` subclass with `link_parameter` and `parameters_changed` | `link_parameter` 1,782 |
| `paramz_direct_imports` | `from paramz import …`; GPy `Param` is a `paramz.Param` | CIP-000F routing |
| `gpy_util_caching_import` | `from GPy.util.caching import Cache_this` (pre-paramz location) | Old code; absent in both versions, recorded only |
| `sparse_regression` | `SparseGPRegression` fit and predict | 424 |
| `float_of_sparse_log_likelihood` | `float(m.log_likelihood())` on a sparse model | `log_likelihood` 2,704 |
| `classification_ep` | `GPClassification` with EP | 236 |
| `coregionalized` | `ICM` + `GPCoregionalizedRegression`, predict with `Y_metadata` | 132 |
| `bayesian_gplvm` | short Bayesian GPLVM fit | 169; PyDeepGP |
| `hmc_full_priors`, `hmc_mixed_priors` | HMC with a prior on every unfixed parameter | correct MCMC usage under `require_priors=True` |
| `priors_and_constraints` | bounded constraint, `LogGaussian` prior, fixed noise | `set_prior` 669 |
| `optimize_restarts` | restarts | 912 |
| `pickle_roundtrip`, `to_dict_roundtrip` | in-process round trips | saving |
| `predictive_gradients_and_samples` | `predictive_gradients`, `posterior_samples_f`, `predict_quantiles` | 315 / 198 / 195 |
| `normalizer_and_mean_function` | `normalizer=True` with a `Linear` mean function | 1,572 / 1,034 |
| `kernel_algebra_and_active_dims` | ARD `RBF` × `Linear` + `Bias` + `White` over `active_dims` | kernel algebra |
| `heteroscedastic` | per-point noise set by regex and fixed | 70 |
| `warped_gp` | `WarpedGP` | 99 |
| `regex_param_access_and_print` | `m['.*lengthscale'] = …`, `str(m)`, `parameter_names()` | everywhere |

**Growing the corpus.** After this CIP is accepted, sample about 200 hits
from the census queries (weighted by count, stratified across the areas
above), read them, and write a new idiom wherever a pattern is not yet
covered. Target 60–80 idioms for 1.16.0. Each idiom is written by us from
the pattern, not copied from the source file (the sources carry many
different licences); `PROVENANCE.md` records the URLs that motivated it.

**Tolerances.** The prototype run showed why two tiers are needed (see
First results): optimiser end points move by ~1e-5 relative when the
floating-point order of operations changes, even when the objective is
unchanged. So:

- **Fixed-parameter values** (log-likelihood, gradients, predictions at
  set parameters): `rtol=1e-10`, matching CIP-0010 Workstream C value parity.
- **Fitted values** (anything after `optimize`): `rtol=1e-4` on the
  objective and predictions; parameters compared only where the optimum is
  well determined.
- **Exceptions and warning categories**: exact. A new warning is reported
  and must be listed as expected in the baseline update (as the 1.16 MCMC
  `FutureWarning` would be).

**Baselines.** Recorded once per baseline release and committed as JSON,
so a release run installs only the candidate. `compare.py --baseline live`
rebuilds them by installing the baseline release from PyPI in a second
environment, the same two-install pattern as
`numerical_stability/compare.py`. After a release ships, its outputs
become the next baseline.

### Part 2 — Downstream suites

`packages.toml` lists, for each tier 1 and tier 2 package: repository,
pinned commit, install command, test command, timeout and a list of tests
known to fail for reasons unrelated to GPy. `run_downstream.py` installs
each package twice (baseline GPy, candidate GPy) and reports only tests
that pass on the baseline and fail on the candidate.

Downstream code is third-party code, so it runs in its own workflow with
`permissions: contents: read`, no secrets, never on `pull_request_target`,
and with commits pinned (updated by a reviewed PR, not automatically).

### Part 3 — Saved-model loading (REQ-0002)

`make_fixtures.py`, run under each old release, fits a fixed set of
models (the CIP-0010 golden corpus models plus `SparseGPClassification`,
`GPCoregionalizedRegression`, `GPHeteroscedasticRegression`, `WarpedGP`,
`BayesianGPLVM`) and saves each three ways: pickle, `save_model` (with
and without `compress`/`save_data`), and `to_dict` JSON. It also saves
predictions at fixed test points. `test_load_saved.py` loads every
fixture in the candidate and compares predictions at the fixed-parameter
tolerance. Pickles that cannot reasonably load (for example across a
class rename) are recorded as known, with a migration note, rather than
silently skipped.

### Part 4 — Notebooks

`nbmake` over GPy's own tutorial notebooks and the notebook collections
in the table above, pinned to commits, with per-notebook timeouts.
Notebooks that download data are allowed to fail on network errors;
those are reported separately from GPy failures.

### Environment matrix

Idioms and saved-model loading run across:

- Python 3.11, 3.12, 3.13, 3.14 on Linux; one cell each on macOS and
  Windows; one Linux aarch64 cell using the released wheel.
- NumPy oldest supported and newest; paramz 0.9.x and 0.10.x.
- With and without matplotlib; Plotly 7.
- One cell with `-W error -W ignore::ImportWarning` (downstream suites that
  treat warnings as errors must not be broken by new 1.16 warnings beyond
  the documented ones).
- One cell installing from the sdist rather than a wheel.

Downstream suites and notebooks run on one Linux cell (newest Python each
package supports) to keep the cost down.

### Triggers and release gate

New workflow `.github/workflows/release-validation.yml`, not another job
in `test-and-deploy.yml`:

- `workflow_dispatch`
- `push` to `release/**` and tags matching `v*rc*`
- `schedule`: monthly

A release candidate may be promoted to final only when:

1. No idiom is `REGRESSION` or `CHANGED VALUES` outside tolerance,
   unless the change is listed in CHANGELOG as intended.
2. Every saved-model fixture loads and predicts within tolerance, or is
   recorded as a known, documented break.
3. No tier 1 downstream test fails on the candidate that passed on the
   baseline. Tier 2 failures are reviewed and either fixed, reported
   upstream or recorded.
4. Notebook failures are all attributable to network or data access.
5. The run is linked from the release notes.

## First results (prototype, 2026-12-08)

Environment: Linux, Python 3.12, NumPy 2.5.5. Baseline GPy 1.15.0 from
PyPI; candidate `release/1.16` at `5d1a5ee3` (reports `1.16.0rc2`, includes
#1390). Outputs in
[`results_1.15.0.json`](./cip001D/idioms/results_1.15.0.json) and
[`results_release-1.16.json`](./cip001D/idioms/results_release-1.16.json).

- **No regressions.** 23 of 25 idioms gave the same results; the
  remaining two raise identically in both versions.
- **HMC idioms use full priors.** Incomplete-prior patterns (Emukit-style)
  are covered by CIP-001B's own regression tests; the release-validation
  corpus instead shows the supported pattern — a prior on every unfixed
  parameter — so the suite stays green under main's hard `require_priors`
  gate and under the soft FutureWarning path on `release/1.16`.
- **Clean under `-W error`.** Fitting GP regression, sparse regression,
  EP classification and Bayesian GPLVM raised no warnings in either
  version (with `ImportWarning` ignored).
- **Sparse optimisation drifts by ~1e-5, but the objective does not.**
  [`probe_sparse.py`](./cip001D/idioms/probe_sparse.py) shows that at fixed
  parameters the sparse and exact log-likelihoods and gradients agree to
  ~1e-14 between versions; from the same start, both versions take 61
  function evaluations and finish ~5e-5 apart in log-likelihood on a flat
  optimum. This is consistent with reordered floating-point operations
  from the CIP-000F Stage 2 extraction, and is why the tolerance has two
  tiers.
- **A pre-existing papercut.** `SparseGPRegression.log_likelihood()` and
  `BayesianGPLVM.log_likelihood()` return a `(1, 1)` array, so the very
  common `float(m.log_likelihood())` raises `TypeError` under NumPy 2.5
  in both 1.15 and 1.16. Proposed as a separate backlog bug.
- **Also pre-existing.** `import GPy` without matplotlib raises under
  `-W error` because of an `ImportWarning`; the legacy
  `GPy.util.caching` import path is absent in both versions.
- **Not yet run.** Downstream suites and notebooks; these need the
  sandboxed workflow described above.

## Alternatives considered

1. **Add the idioms to `GPy/testing`.** Rejected: they need recorded
   baselines from another release, the downstream parts install third-party
   code, and the whole set is too slow for every PR.
2. **Rely on downstream projects to report breakage after release.**
   This is what happened with Emukit and rc2 (CIP-001B); it works only for
   actively maintained projects and only after users are affected.
3. **Run downstream suites only, without idioms.** Rejected: most GPy use
   is in scripts and notebooks that have no tests, and several important
   dependents (GPyOpt, SafeOpt) are dormant, so their suites will decay.
4. **Fold idioms into the CIP-0010 golden corpus.** Partly adopted: the
   corpus checks numerical parity of canonical models, while idioms check
   API *usage patterns* (mutation, subclassing, saving). They share
   tolerance rules and fixtures but stay separate.

## Implementation Plan

**Phase 1 — before 1.16.0 final**

1. Create `release_validation/` with `conftest.py`, `compare.py` and the
   25 prototype idioms split one per file; commit 1.15.0 baselines.
2. Saved-model fixtures from 1.13.2, 1.14.2 and 1.15.0; loading tests.
3. `packages.toml` with tier 1 packages (Emukit, PyDeepGP, ART, Orion,
   Summit, mlai) and GPyOpt and SafeOpt from tier 2; `run_downstream.py`.
4. `release-validation.yml` with the triggers above.
5. Cherry-pick to `release/1.16` (the golden corpus from #1379 is on
   `main` only; cherry-pick it too so the release line has both).
6. Run against the next rc; apply the release gate.

**Phase 2 — after 1.16.0**

1. Grow idioms to 60–80 from a sampled reading of the census, with
   `PROVENANCE.md`.
2. Notebooks via `nbmake`.
3. Remaining tier 2 packages; report the upstream problems listed in the
   survey.
4. Full environment matrix.
5. Move the baseline to 1.16.0.

**Phase 3 — GPy2**

Run the idiom corpus and saved-model fixtures against the GPy2
compatibility layer as the evidence for REQ-0001 and REQ-0002.

## Backward Compatibility

None for users: this adds test infrastructure only. Contributors gain a
new workflow that runs on release branches and tags; it does not run on
ordinary PRs.

## Testing Strategy

- The harness tests itself: `compare.py` has unit tests with synthetic
  result files covering each status label and both tolerance tiers.
- Before relying on it, inject known regressions on a scratch branch
  (a stale cache after `set_XY`, a changed default, a broken pickle load)
  and confirm each one is reported.
- Re-run the census each release and note large shifts in
  `cip/cip001D/survey/`.

## Related Requirements

- [REQ-0001](../requirements/req0001_gpy1-scripts-under-successor.md) — the
  idiom corpus is the concrete set of "GPy1 scripts".
- [REQ-0002](../requirements/req0002_saved-gpy1-models-load.md) — the
  saved-model fixtures.
- CIP-0011 — separate-suite and two-install comparison precedent.
- CIP-0010 Workstream C — golden corpus and tolerance split.
- CIP-0013 — `release/1.16` must match 1.15 defaults.
- CIP-001B — the Emukit/rc2 breakage this suite is designed to catch.
- CIP-0008 / CIP-000A — release pipeline and tiered CI that this plugs into.

## Implementation Status

- [x] Survey: downstream packages and API census (`cip/cip001D/survey/`)
- [x] Prototype idioms, comparison and first 1.15.0 vs `release/1.16` run
- [x] `release_validation/` directory, harness, split idioms and 1.15.0 baselines
- [x] Saved-model fixtures generated for 1.13.2 / 1.14.2 / 1.15.0 / 1.16.1; all load on `main`
- [x] Downstream runner and `packages.toml`; first live run (Emukit, 1.16.1 vs `main`) done 2026-12-22, 6 new failures from the intended MCMC-priors change; other packages not yet run
- [x] `release-validation.yml`
- [ ] Cherry-pick to `release/1.16`; run against the next rc
- [ ] Phase 2 items

## References

- Survey data and prototype: [`cip/cip001D/`](./cip001D/)
- [CIP-0011](./cip0011.md) — `numerical_stability/compare.py`
- [CIP-0010](./cip0010.md) — Workstream C golden corpus; PR #1379
- [CIP-001B](./cip001B.md) — Emukit evidence on 1.16.0rc2
- [CIP-0013](./cip0013.md) — release ladder
