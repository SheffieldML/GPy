---
author: Neil Lawrence
created: "2026-12-21"
id: "001F"
last_updated: "2027-01-01"
status: "Accepted"
compressed: false
related_requirements:
- "0001"
- "0002"
- "0003"
- "0004"
- "0005"
related_cips:
- "0001"
- "0008"
- "000B"
- "000D"
- "000E"
- "0010"
- "0013"
- "0016"
- "0017"
- "0018"
- "0019"
- "001A"
- "001B"
- "001C"
- "001D"
- "0021"
tags:
- cip
- release
- release-1.20
title: "GPy 1.20 release plan: scope, gates and schedule"
---

# CIP-001F: GPy 1.20 release plan: scope, gates and schedule

> **Note**: CIPs describe HOW to achieve requirements (WHAT).
> Use `related_requirements` to link to the requirements this CIP implements.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-12-21; February schedule, warn during unpickling)
- [ ] In Progress - Actively being implemented
- [ ] Implemented - Work complete, awaiting verification
- [ ] Closed - Verified and complete
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

This CIP coordinates the first release of the `main` line, GPy **1.20.0**. It
does not redesign anything: each piece of work stays in its own CIP. Here we
fix the scope, the gates each piece must pass, the freeze rule and the dates.

The version is **1.20**, not 1.2: `1.2.0` sorts below 1.15 on PyPI (CIP-0013).
1.20 is still GPy 1. It is the GPy2-compatible line on which the CIP-0010
deprecations first become visible, so it removes nothing that is only
deprecated (REQ-0003). Removing the vendored paramz (CIP-0017 Phase 5b) belongs
to GPy2 and is out of scope.

## Motivation

`main` has diverged from `release/1.16` through CIP-0010, CIP-0016, CIP-0017
and CIP-000E. Users meet that divergence the day 1.20 appears on PyPI. The
1.16 release candidates showed the cost of finding a default-behaviour break
downstream: Emukit failed on 1.16.0rc2 (CIP-001B). 1.20 changes more defaults
than 1.16 did, so it needs explicit gates, a downstream soak and release notes
that list every intended behaviour change.

The planned work for the release is spread across about fifteen CIPs and the
backlog. Without one plan, the release date is set by whichever of them
finishes last.

## Detailed Description

### Schedule

| Milestone | Date | Meaning |
|-----------|------|---------|
| Plan accepted | 2026-12-21 | Scope and dates below fixed |
| Scope checkpoint | 2027-01-11 | Each in-scope feature CIP is either on track for rc1 or moved to 1.20.x |
| Feature freeze / 1.20.0rc1 | **2027-01-25** | Every in-scope item is merged or moved to 1.20.x; tag `v1.20.0rc1` from `main` |
| rc2 (if needed) | 2027-02-08 | Fixes from the downstream soak only |
| 1.20.0 final | **2027-02-15** | Tag `v1.20.0` from `main` |

The dates follow the release cadence (1.14.0 on 2026-08-05, 1.15.0 on
2026-10-24, 1.16.0 on 2026-12-11). The release work sets the date: the LQ
default, validation, deprecation coverage and release notes. The feature
CIPs are in scope for the 1.20 series and ship in 1.20.0 if they are merged
by the freeze. The soak is three weeks, longer than 1.16's twelve days,
because 1.20 changes more defaults.

**Freeze rule.** An in-scope item that is not merged by rc1 ships in a later
1.20.x release rather than moving the date. Additive features can land after
1.20.0. Default changes cannot, because they must arrive with the 1.20
behaviour-change notes. So the LQ default, the paramz warnings and the
`LFM1` deprecation are rc1 blockers, while CIP-0018, CIP-0019, CIP-001A
and the CIP-0001 follow-ups are not.

### Release mechanics (CIP-0008, CIP-0013)

- Bump `pyproject.toml` and `GPy/__version__.py` on `main`. Both still read
  `1.15.0`, behind even `release/1.16` (1.16.1). Use `1.20.0.dev0` now and
  `1.20.0rc1` at the freeze.
- Tag from `main`, following the CIP-0013 branch table. Cut `release/1.20` at
  rc1 only if `main` needs to take post-freeze GPy2 work.
- Check the PyPI trusted publisher names the `release` environment. It is
  unticked in CIP-0008, although 1.16.0 and 1.16.1 published. Reconcile
  CIP-0008's status, which `cip/README.md` lists as Closed but the CIP file
  lists as In Progress.

### Default changes shipped in 1.20

1. **LQ default for sparse inference (CIP-0013 step 3).** `VarDTC`, `FITC`,
   `var_dtc_ops.condition` and the EP sparse path default to
   `sparse_linalg="stable"` on `main`. The change goes to `"lq"` only after the
   CIP-0011 cells show no regression against `stable`. `stable` stays as the
   documented escape hatch. CIP-0013 and REQ-0004 close with this change.
2. **Already on `main`, to be confirmed and listed:** Cython removed
   (CIP-000E Phase 2); MCMC `require_priors=True` by default (CIP-001B); bare
   `unconstrain*` refreshes `optimizer_array`; `optimize(messages=True)` no
   longer lags one evaluation; `NegativeExponent` gradient and `set_prior`
   transform fixes (CIP-0017 Phase 3); model-level parameter ties
   (CIP-0017 Phase 4e); the `FutureWarning`s in `DEPRECATIONS.md`.

### Performance gate (CIP-000E)

With Cython gone, the NumPy/BLAS primitives are the only implementation.
They have been benchmarked on macOS with Apple Accelerate only. Before rc1:

- Run the Cholesky Murray soak on Linux with OpenBLAS and MKL, multicore
  (backlog `2026-11-16_cip000E-cholesky-murray-soak`), and the other Phase 1
  hotspots, against 1.16.1 with Cython.
- Gate: no hotspot slower than 1.16.1 by more than the CIP-000E tolerance on
  either platform, or a recorded exception in CIP-000E.
- Update the CIP-0008, CIP-000A and CIP-000C cross-references to the
  pure-Python build (open item in CIP-000E).

*Linux result (2026-12-23).* The gate workflow ran on OpenBLAS and MKL (PR
#1415; ratios in CIP-000E, "Linux gate run"). Cholesky, the triangular maps
and `symmetrify` tie within 5%, and the stationary and coregionalize-reduce
primitives are faster. Two results fail: coregionalize `K` (2.4× to 6.9×
slower) and SparseGP objective and gradients (about 1.4× slower on both
builds). Each needs a fix or a recorded exception before rc1. The macOS run
on AC power is still outstanding.

*Model-level gate (proposed 2026-12-21, rewritten 2027-01-01).* The hotspot
benchmarks above time primitives in isolation. They do not show what a user
sees when fitting a whole model, and nobody outside this repository can rerun
them. gp-scuderia (its CIP-0011) times whole models in two environments. The
base has GPy 1.16.1, the last release with Cython. The subject has the
checkout. Both have the same gp-scuderia, Python, NumPy and SciPy:

```bash
base/bin/gp-scuderia benchmarks generate --out data --tier pr
base/bin/gp-scuderia pair gpy --base base/bin/python --subject subject/bin/python \
    --data data --threads 1 --rounds 5 --fail-over 1.10 --json pair.json
```

It alternates between the two, so that a machine that slows down affects both
alike. It covers exact, coregionalized, Laplace, sparse and GPLVM models:
the log likelihood with prediction, or the GPLVM bound, and the gradient of
the exact, sparse and GPLVM models. It also fails if the two versions compute
different numbers. The `models` job in
`.github/workflows/performance-gate.yml` runs it on Linux with the PyPI wheels
(OpenBLAS). MKL is covered by the hotspots only. macOS is run by hand with the
same commands, idle and on AC power.

- **Limit: 1.10 (proposed).** CIP-000E gives no number for a tie. On GitHub's
  Linux machines 1.16.0 paired with itself had medians from 0.98 to 1.01 on
  one thread. Resampled to five rounds, a limit of 1.10 gave no false alarm
  and caught every added slowdown of 1.25. That is one run.
- **One thread.** With four threads the sparse and Laplace timings vary from
  0.2 to 4 times between rounds, so they cannot be compared. Exact models are
  also timed with all threads, for information.
- **Noise control.** The job first pairs 1.16.1 with itself under the same
  limit. If that fails, the machine is too noisy and the gate says nothing.
- **Failures.** A slower or an inconclusive case fails the job. It needs a fix,
  more rounds if inconclusive, or an exception recorded in CIP-000E and added
  to the job as a `--fail-over 'PATTERN=RATIO'`.

*First result, macOS (2027-01-01).* The job's steps, run on an arm64 Mac on AC
power with little else running, one thread, five rounds. The noise control
passes: every 1.16.1 median is within 2% of itself.

| Models | This tree / 1.16.1 |
|---|---|
| Exact | 0.89 to 0.99 |
| Coregionalized | 0.93 and 1.03 |
| Laplace | 0.99 and 1.05 |
| GPLVM | 1.07 to 1.10; the gradient at n=400 (1.104) is just over the limit |
| Sparse (VarDTC and FITC) | **1.34 to 1.53**, all eight timings fail |

The sparse slowdown is the cost of the LQ default. With `sparse_linalg`
set back to `"stable"` in this tree, the same eight timings are 1.01 to 1.07.
Coregionalized models do not show the slowdown that the `K` hotspot has at
larger sizes. Sparse models need a faster LQ path or a recorded exception
before rc1.

*After the LQ speed-up (2027-01-01).* `lq` no longer computes the orthogonal
factor, which the sparse models do not use. The GPLVM excess came from the
benchmark: it computed the model three times in this tree and twice in 1.16.1.
gp-scuderia now computes it once (SheffieldML/gp-scuderia#37), and the job's
pin includes that.

| Models | macOS | Linux |
|---|---|---|
| Sparse, VarDTC | 1.01 to 1.03 | 1.02 to 1.06 |
| Sparse, FITC | 1.02 to 1.04 | **1.06 to 1.12**: two over the limit, one inconclusive |
| GPLVM | 1.00 to 1.02 | not yet run with the new pin |

The other Linux timings were 0.79 to 1.04. The FITC excess on Linux is not
explained yet.

The reports are attached to the release notes, so anyone can rerun the
comparison. `benchmarks/cip000E/` stays the gate for individual primitives.
Paired timing is on gp-scuderia `main` but not in a release, so the job pins a
commit. Move it to a release before rc1. Whether this gate blocks rc1 is
decided at the 2027-01-11 scope checkpoint.

### Release validation (CIP-001D)

- Generate saved-model fixtures for 1.13.2, 1.14.2, 1.15.0 and 1.16.1. Load
  them on `main` with `GPy.load` and `pickle` (REQ-0002, REQ-0005).
- First live run of the downstream runner (`packages.toml`), Emukit first.
- Run the idiom corpus 1.16.1 against `main`. Every difference is either an
  intended 1.20 change, recorded in the release notes, or a bug that blocks
  rc1.
- Repeat on rc1 and rc2. A downstream break that is not an intended change
  blocks the final release.
- *Amendment (proposed 2026-12-21; gp-scuderia CIP-0011 accepted 2026-12-27).* Run
  `gp-scuderia compare gpy --against gpy@1.16.0` with a pinned gp-scuderia
  release on `main`, rc1 and rc2. This is the cross-version parity check in
  the CIP-0010 Workstream C amendment. Every deviation outside the
  gp-scuderia CIP-000B tolerance is either an intended 1.20 change, listed in
  the release notes, or a bug that blocks rc1. The goldens cover the sparse
  models, and their `gpy@1.16.0` numbers were generated under `stable`, so
  this run also checks that the `lq` default stays within tolerance of 1.16.
  *Implemented 2026-12-28* in `.github/workflows/gp-scuderia.yml`, which runs
  on GPy pull requests, `main`, `release/**` and `v*rc*` tags. It pins
  gp-scuderia `v0.1.0`, tagged 2026-12-29. It also runs the
  gp-scuderia `pr` benchmarks (up to 2000 points) against references
  generated by GPy 1.16.0, because the goldens have only 5 to 8 points.

### Deprecation coverage, including the vendored paramz

REQ-0003 needs every name that does not carry into GPy2 to warn visibly in
1.20. A check on 2026-12-21 (`.venv`, `main` at `b05457bb`) shows that
CIP-0017 Phase 5a covers constructing and pickling objects, but not the
module paths themselves:

| User code | Warns today |
|-----------|-------------|
| `GPy.Param(...)`, `GPy.Parameterized` subclass, `GPy.ObsAr(...)` | yes |
| `paramz.Param(...)`, `paramz.Parameterized()`, `paramz.ObsAr(...)` | yes (same classes) |
| `m.pickle(f)`, `GPy.core.parameterization.paramz_load(f)` | yes |
| ordinary model use (`GPRegression`, optimise, constrain) | no (intended) |
| `GPy.load(f)` | no (intended) |
| `import paramz`, `import paramz.transformations`, `paramz.caching.Cache_this` | **no** |
| `paramz.load(f)` | **no** |
| subclassing `paramz.Model` directly | **no** |
| `import GPy.core.parameterization._paramz` | **no** |
| `GPy.Param` / `GPy.ObsAr` attribute access without constructing | no (acceptable) |

The silent rows matter because `_paramz_bootstrap.install_paramz_aliases`
puts the vendor on `sys.modules["paramz"]`. A script written against upstream
paramz runs on GPy's copy without any sign that the name disappears in GPy2.

Proposed fix, as CIP-0017 Phase 5a follow-up:

- Register `paramz` and its aliased submodules as module objects whose
  attribute access emits one `FutureWarning` ("paramz is vendored inside GPy
  1.x and is not carried into GPy2"). Registry key: `paramz-module`.
- The warning applies only when the accessing frame is outside the `GPy`
  package. That keeps GPy's internal use and `GPy.load` silent, the same rule
  Phase 5a uses.
- `paramz.Model` subclassing and `paramz.load` are covered by the same module
  warning. They need no separate rows.
- Tests: one per silent row above, and a check that ordinary model use,
  `GPy.load` and loading a pickled 1.15 model raise no `FutureWarning`.
- **Decided at Accept (2026-12-21): unpickling warns.** When the user calls
  `pickle.load` on an old pickle that references `paramz.*` class paths, the
  pickle machinery resolves the classes from C, so the accessing frame is the
  user's, and the module warning fires. That is the intended behaviour: those
  paths do not resolve in GPy2. The warning names `GPy.load` and
  `Model.save_model` as the way forward. `GPy.load` itself stays silent and
  must still load the pickle (REQ-0002); the test covers both.

Also in this workstream:

- **`LFM1`** (backlog `2026-11-13_cip000D-deprecate-lfm1`):
  `GPy/kern/src/lfm1.py` still exists, although backlog
  `2025-08-15_implement-lfm-kernel-core` records it as removed. Add a
  `FutureWarning` through `GPy.util.deprecation` pointing at `EQ_ODE1`, and
  remove the file in GPy2.
- **Audit**: every `DEPRECATIONS.md` row has a test that it fires once and
  that nothing deprecated was removed in 1.20.

### In-scope features

These are in scope for the 1.20 series. Each ships in 1.20.0 if it is merged
by the freeze; the scope column is the target for that.

| CIP | 1.20.0 scope | Remaining work |
|-----|--------------|----------------|
| CIP-0001 LFM kernel | Close as delivered by `EQ_ODE1` (LFM1/SIM) and `EQ_ODE2` (LFM2/DISIM) | MATLAB GPmat comparison for SIM/DISIM (backlog in progress); per-output delay for `EQ_ODE1` (backlog `2026-11-29_eq-ode1-delay-parameter`); docs naming them LFM kernels; `LFM1` deprecation above |
| CIP-0018 kernel input and diagonal gradients | Phases 1 and 2 | Phases 3 (second-order) and 4 (specialised) if ready by freeze |
| CIP-0021 inner-product kernels (added 2026-12-30) | Phases 1 to 4 | Accept the CIP; shared functions, internal base class and `ReLU`. The `Poly` part needs CIP-0018 Phase 1 |
| CIP-0019 block Laplace and softmax | Steps 1 to 6 | Decide its seven open questions at Accept; remove `LaplaceBlock` (backlog `2026-11-30_remove-laplace-block`) |
| CIP-001A state-space | Phases 1 to 3 | Phase 4 (pytree, JAX/PyTorch autodiff, parallel scan) is the largest item; only the parts merged by freeze ship in 1.20.0 |
| CIP-001C aperiodic Matérn | Close | Notebook item after an editable install |
| CIP-000B latent explorer (vidden) | Close | Port stick/oil/faces demos; Plotly skeleton view and drop VPython; stop GPy examples importing `visualize`; example docs |
| CIP-0016 / CIP-0017 / CIP-0010 / CIP-001E | Verify and close | CIP-0017 Phase 5b stays open for GPy2 |
| CIP-001B | Close | 1.16.0 shipped with the warning; `main` keeps the hard fail |

The two biggest scheduling risks are CIP-001A Phase 4 and the CIP-0019 open
questions. At the 2027-01-11 checkpoint, anything not on track moves to
1.20.x.

### Scope checkpoint (2027-01-11)

*Pre-checkpoint assessment, 2026-12-23. The owner confirms or overrides each
row on 2027-01-11.* "On track" means the CIP can be merged by the rc1 freeze
(2027-01-25) without changing a default after rc1.

| CIP | State on 2026-12-23 | Recommendation |
|-----|---------------------|----------------|
| CIP-0018 kernel input and diagonal gradients | Proposed; no implementation commits | Move to 1.20.x unless Phase 1 is Accepted and merged by 2027-01-11 |
| CIP-0019 block Laplace and softmax | Proposed; branch `lawrennd/cip0019-multiclass-likelihood` holds only the proposal; seven open questions undecided | Move to 1.20.x. `LaplaceBlock` removal stays in 1.20.0 only if it lands independently |
| CIP-001A state-space | Proposed; no implementation commits | Move to 1.20.x. Phases 1 to 3 cannot reach Accepted, implementation and review in four weeks |
| CIP-000B latent explorer (vidden) | In Progress; four open items (demo port, Plotly skeleton, examples off `visualize`, example docs) | Keep. The `visualize` deprecation warning already ships; the remaining items are in vidden and the examples, not GPy defaults, so they can land up to the freeze |

CIP-0021 was added to the scope on 2026-12-30, after this assessment. It needs its own row on 2027-01-11.

None of the moved CIPs changes a default, so moving them does not affect the
freeze rule. The model-level performance gate is also covered by the
checkpoint. When this was written it could not run. It can since 2027-01-01
(see "Performance gate"), so the decision is whether it blocks rc1 or moves to
1.20.x and leaves the hotspot gate alone to block rc1.

### Open bugs

- `2026-12-04_drosophila-knirps-py3-slices` (High): Python 2 division and
  pandas `Series[:, None]` in the dataset loader.
- `2026-11-30_logistic-basis-func-cross-grad-bugs` (Medium): swapped operands
  and a missing variance factor in `update_gradients_full` for `X2 is not None`.

Both are fixed on `main`. Correction of 2027-01-01: neither was backported to
`release/1.16`, as this section used to say. The `drosophila_knirps` fix is on
the branch `small-fixes-1.16` for 1.16.2. The `LogisticBasisFuncKernel` fix is
only on `main`: it affects direct calls with `X2`, and 1.16 has no models that
need them.

### Documentation

- Turn the `Unreleased` CHANGELOG section into 1.20.0 notes, with three
  sections: behaviour changes, deprecations (link to `DEPRECATIONS.md`) and
  new features. Keep the CIP-phase entries below them.
- Fill in `docs/migration/` (`README.md`, `saved-models.md`,
  `custom-kernels.md`) for 1.16 to 1.20, including the `stable` escape hatch
  and the MCMC priors recipe.
- Compress the closed CIPs that `whats-next` lists, and refresh the
  `cip/README.md` status table, which is out of date.

## Implementation Plan

1. **Accepted (2026-12-21):** February schedule; unpickling warns.
2. **Backlog tasks:** one task per workstream (release mechanics, LQ default,
   performance, validation, deprecation coverage, bugs, documentation, CIP
   closeout), plus a tracking task for the CIP-0001 LFM follow-ups. The
   feature CIPs keep their own backlogs.
3. **By 2027-01-11:** version bump; paramz module warnings and `LFM1`
   deprecation; two bugs; saved-model fixtures; Linux soak; scope checkpoint.
4. **By 2027-01-25:** LQ default after the CIP-0011 gate; downstream first
   live run; release notes and migration docs; freeze; tag rc1; run CIP-001D
   on rc1; announce on Discussions for downstream testing.
5. **2027-02-08:** rc2 if the soak finds problems.
6. **2027-02-15:** final release, close this CIP, open the 1.20.x
   maintenance policy.

## Backward Compatibility

The default changes are listed above and are the point of 1.20. Everything
that 1.20 deprecates still works and warns. Users who must keep 1.16
behaviour stay on 1.16.x, which keeps receiving bug fixes from
`release/1.16`. Saved models from 1.13.2 onward must load (REQ-0002).

## Testing Strategy

- Full unit suite on the CI matrix and the optional JAX job.
- CIP-0011 numerical stability cells for the `stable` and `lq` modes.
- CIP-001D: idioms, saved-model fixtures and downstream runner on `main`,
  rc1 and rc2.
- CIP-000E benchmark harness on macOS (Accelerate) and Linux (OpenBLAS, MKL).
- Deprecation tests: one per `DEPRECATIONS.md` row and one per silent paramz
  path above.

## Related Requirements

- REQ-0001: GPy1 scripts run under the successor (idiom corpus).
- REQ-0002: saved GPy1 models load (fixtures).
- REQ-0003: deprecations visible before the successor (warning coverage).
- REQ-0004: sparse linalg modes (LQ default).
- REQ-0005: safe saved-model loading.

## Implementation Status

- [x] Plan accepted; dates and scope fixed (2026-12-21)
- [x] Backlog tasks created (2026-12-21)
- [ ] Version bumped on `main`
- [ ] Paramz module-path warnings and `LFM1` deprecation
- [ ] Open bugs fixed and backported
- [ ] Linux performance soak passed
- [ ] Model-level performance gate passed, or exceptions recorded (workflow written; needs its first GitHub run)
- [ ] LQ default after CIP-0011 gate
- [ ] Saved-model fixtures and downstream live run
- [ ] gp-scuderia parity against 1.16.0 in CI (workflow written; needs its first GitHub run)
- [ ] In-scope CIPs merged or moved at freeze
- [ ] Release notes and migration docs
- [ ] rc1 tagged and validated
- [ ] 1.20.0 released

## References

- CIP-0013 branch and release table (`cip/cip0013.md`, "Default cutover, release ladder, and branches")
- CIP-0010 deprecation contract; `DEPRECATIONS.md`; `GPy/util/deprecation.py`
- CIP-0017 Phase 5a/5b; `GPy/core/parameterization/_paramz_bootstrap.py`
- CIP-001D `release_validation/`
- CIP-001B Emukit evidence on 1.16.0rc2
- gp-scuderia CIP-000E (reference profiles, `gpy@1.16.0`) and CIP-0011 (installable releases, paired timing; In Progress)
