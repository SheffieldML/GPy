---
author: Neil Lawrence
created: "2026-12-07"
id: "001B"
last_updated: "2026-12-23"
status: "Closed"
compressed: false
related_requirements: ["0003"]
related_cips: ["0010", "0013"]
tags:
- cip
- mcmc
- hmc
- priors
- compatibility
- testing
- release-1.16
- emukit
title: "1.16 MCMC prior gate: FutureWarning by default; harden in 1.20"
---

# CIP-001B: 1.16 MCMC prior gate — FutureWarning by default; harden in 1.20

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work
- [x] In Progress - Actively being implemented
- [x] Implemented - Work complete, awaiting verification
- [x] Closed - Verified and complete (2026-12-23)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

GPy 1.16.0rc1/rc2 default HMC and Metropolis–Hastings to `require_priors=True`, raising `ValueError` when any unfixed parameter lacks a prior. That corrects an incorrect sampling target for constrained parameters (transform Jacobians enter only via `log_prior`), but it is a **default-behaviour break** on the compatible maintenance line.

Downstream validation against Emukit (unit, integration, and notebook suites on GPy `1.16.0rc2`) shows real breakage on common patterns: batch BO / local penalization (HMC with no priors), and “kern prior only” fixtures / Fabolas (noise still free).

This CIP restores **1.15-compatible defaults for 1.16.x**: allow sampling without full priors, emit a visible `FutureWarning` that names the missing parameters, keep `require_priors=True` as an opt-in hard gate, and flip the default to hard-fail in **1.20**. It also adds the Emukit-derived MCMC regression tests that would have caught the rc surprise.

## Motivation

- **Release contract.** CIP-0013 defines `release/1.16` as additive / compatible: default behaviour matches 1.15. A hard fail on previously runnable HMC/MH violates that contract.
- **Usage feedback.** CIP-0010 Accept decision 3 kept `mcmc` without deprecation “until usage feedback arrives.” Emukit is that feedback: the gate is correct in intent, too aggressive as a 1.16 default.
- **Silent wrong target is still bad.** Sampling transformed parameters without priors omits the Jacobian and targets a flat density in unconstrained coordinates. Users should see a **visible** warning (REQ-0003 house style: `FutureWarning`), not a silent continue forever — and not an abrupt break on the compat line.
- **Test gap.** GPy’s existing MCMC tests cover (a) no priors → raise, (b) full hyperpriors → sample, (c) `require_priors=False` → escape. They miss the common partial-prior pattern Emukit uses (`kern.set_prior(...)` only; noise free), and the valid recipe (kern priors + fixed noise).

## Detailed Description

### Current behaviour (1.16.0rc2)

`GPy.inference.mcmc.util.assert_mcmc_priors` raises when any unfixed `param_array` index has no prior. `HMC`, `HMC_shortcut`, and `Metropolis_Hastings` call it with default `require_priors=True` on construct and again on `sample`.

### Target behaviour

#### 1.16.x (`release/1.16`, including a post-rc fix before 1.16.0 final)

| Call | Missing unfixed priors | Behaviour |
|------|------------------------|-----------|
| `HMC(..., require_priors=None)` / default | yes | Sample (1.15-compatible); emit one `FutureWarning` naming missing params and stating that 1.20 will require priors by default |
| same | no | Sample; no warning |
| `HMC(..., require_priors=True)` | yes | `ValueError` (today’s message) |
| `HMC(..., require_priors=False)` | yes | Sample; **no** warning (explicit opt-out of both gate and warning) |

Same table for `Metropolis_Hastings` and `HMC_shortcut`.

Default parameter semantics:

- Change the default of `require_priors` from `True` to `None` (or introduce a tri-state / sentinel) so:
  - `None` → warn-and-continue (1.16 default)
  - `True` → hard fail
  - `False` → silent allow
- Alternatively keep a bool default of `False` for 1.16 and document that 1.20 flips it to `True`, while always warning when priors are missing unless `require_priors=False`. Prefer the tri-state so `require_priors=True` remains available and unambiguous in 1.16 docs and Emukit-facing advice.

Warning text should:

1. Name missing parameters (reuse the detail list already built in `assert_mcmc_priors`).
2. Explain that transformed parameters omit the Jacobian without a prior.
3. Tell users to set priors (or fix parameters), or pass `require_priors=True` now / expect hard fail in 1.20.
4. Use `FutureWarning` (visible by default), not `DeprecationWarning`. Prefer a direct `warnings.warn(...)` from `assert_mcmc_priors` rather than the CIP-0010 `REGISTRY` helper, because this is a **behaviour-default migration**, not “feature removed in GPy2.” Optional: register a short cross-link in changelog / MCMC docstring only.

#### 1.20 (`main`)

- Default `require_priors=True` (hard fail).
- Keep `require_priors=False` as the explicit escape hatch for intentional flat-in-unconstrained sampling.
- Retire the warn-and-continue default path (or keep warning only if somehow reached).
- Changelog + migration note: “after 1.16 FutureWarning window, MCMC requires priors by default.”

### Emukit evidence (what broke on 1.16.0rc2)

Environment: Emukit 0.5.1 + GPy 1.16.0rc2, Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1.

| Suite | Result | Failure mode |
|-------|--------|--------------|
| Unit | 432 passed, 6 failed | All `ValueError` from MCMC prior gate |
| Integration (non-notebook) | 29 passed, 1 failed | Local penalization loop → HMC |
| Notebooks | 16 passed, 1 failed | `Emukit-tutorial-basic-use-of-the-library.ipynb` (`batch_size=5` → local penalization → HMC) |

Concrete Emukit patterns:

1. **No priors at all** — `BayesianOptimizationLoop` with `batch_size > 1` uses `LocalPenalizationPointCalculator` → `IntegratedHyperParameterAcquisition` → `GPyModelWrapper.generate_hyperparameters_samples` → `GPy.inference.mcmc.HMC(model)` with a plain `GPRegression`.
2. **Partial priors** — tests/fixtures and Fabolas call `model.kern.set_prior(...)` but leave `Gaussian_noise.variance` free and unconstrained by a prior; gate still raises.
3. **Valid recipe already in Emukit** — the hyperparameter-integration notebook sets kern priors **and** `likelihood.variance.constrain_fixed(...)`; it passed under the hard gate. That recipe should be a GPy regression test.

### Testing plan (GPy) — include in this CIP

Extend `GPy/testing/test_inference.py` (`TestHMCSampler` / MH equivalents):

1. **Partial priors warn (1.16) / fail (1.20)** — `m.kern.set_prior(...)` only; under 1.16 default, expect `FutureWarning` matching missing `Gaussian_noise` / noise variance; sampling still proceeds. Under `require_priors=True`, expect `ValueError` naming the noise parameter.
2. **Full no-prior path** — update today’s “requires priors” test for the 1.16 default: expect `FutureWarning` rather than raise; keep a separate test that `require_priors=True` still raises.
3. **Valid Emukit-style recipe** — kern priors + `likelihood.variance.constrain_fixed(...)` → HMC succeeds with **no** warning.
4. **Full hyperpriors recipe** — already present; retain as the “sample everything” path.
5. **Explicit opt-out** — `require_priors=False` → no warning, no raise (already partly covered; assert no `FutureWarning`).
6. **MH parity** — mirror the partial-prior and default-warning cases for `Metropolis_Hastings`.

Optional follow-on (not blocking 1.16.0): a short note in MCMC module docstring / user guide pointing at the two valid recipes (full hyperpriors; or fix noise + prior on free kernel params).

### Alternatives considered

1. **Keep hard fail in 1.16; fix Emukit only.** Rejected for the compat line: Emukit is one consumer; any script that called HMC without full priors breaks the same way. The mathematical fix belongs behind a warning window first.
2. **Soft-fail only for “partial” priors, hard-fail for none.** Rejected as inconsistent and harder to explain; both cases share the same Jacobian issue for transformed free params.
3. **Default `require_priors=False` with no warning.** Rejected: re-hides the incorrect target; contradicts REQ-0003’s preference for visible migration signals.

## Implementation Plan

1. **Behaviour change on `release/1.16` (and tag into next 1.16 rc / 1.16.0)**
   - Teach `assert_mcmc_priors` a mode: `raise` | `warn` | `ignore` (driven by `require_priors` True / None / False).
   - Switch HMC / MH / HMC_shortcut defaults to warn-and-continue.
   - Preserve today’s `ValueError` message when raising.
   - Update CHANGELOG under 1.16 (note rc2 hard fail was too aggressive; 1.16.0 softens).

2. **Tests (same PR as behaviour change)**
   - Implement the six cases in Testing Strategy / Detailed Description.
   - Run full `GPy/testing` on the 1.16 branch.

3. **Docs**
   - MCMC class docstrings: document tri-state / default, 1.20 flip, and the two valid recipes.
   - One-line pointer in `docs/migration/README.md` or CHANGELOG only (avoid a separate design doc).

4. **1.20 follow-through** (separate PR on `main`, after 1.16.0 ships)
   - Flip default to `require_priors=True`.
   - Adjust tests: default path expects raise; warning-default tests become 1.16-only or deleted.
   - Changelog entry for the flip.

5. **Downstream signal (out of repo / optional)**
   - Note for Emukit: once 1.16.0 warns instead of raising, Emukit suites should go green again; still recommend setting noise prior or fixing noise before HMC so warnings stay quiet and 1.20 will not break them.

## Backward Compatibility

- **1.16.0 vs 1.15:** HMC/MH without full priors run again (compatible). New: `FutureWarning` on that path.
- **1.16.0 vs 1.16.0rc1/rc2:** Softens the rc hard fail — intentional correction before final.
- **Callers already passing `require_priors=True`:** Unchanged (still hard fail).
- **Callers already passing `require_priors=False`:** Unchanged (still silent allow).
- **1.20:** Planned break of the warn-and-continue default after the 1.16 warning window (aligned with CIP-0010 / REQ-0003).

## Testing Strategy

- Unit tests listed above in `test_inference.py`.
- Manual / CI: confirm Emukit unit + local-penalization integration + `Emukit-tutorial-basic-use-of-the-library.ipynb` pass against a build of this change (smoke; Emukit need not join GPy CI).
- Lint / format per project norms on touched files only.

## Related Requirements

- [REQ-0003](../requirements/req0003_deprecations-visible-before-successor.md) — visible `FutureWarning` migration signals (house style; this CIP applies the same visibility idea to an MCMC default flip, not a GPy2 feature drop).
- CIP-0013 — `release/1.16` compatible defaults.
- CIP-0010 — retain MCMC until usage feedback; Emukit is that feedback.

## Implementation Status

- [x] Soften `assert_mcmc_priors` / HMC / MH defaults on `release/1.16` (warn-and-continue) — [#1390](https://github.com/SheffieldML/GPy/pull/1390)
- [x] Add partial-prior, fixed-noise recipe, and default-warning tests (1.16)
- [x] Update CHANGELOG + MCMC docstrings for 1.16
- [x] Cut / verify next 1.16 rc or 1.16.0 with Emukit smoke (1.16.0 and 1.16.1 published; Emukit unit tests 439 passed on 1.16.1, 2026-12-22)
- [x] On `main` (1.20): Emukit-derived regression tests adapted for hard-fail default (partial kern prior → raise naming ``Gaussian_noise``; fixed-noise + kern prior → samples). Default on ``main`` already raises (`require_priors=True`); no further flip needed beyond keeping that posture.
- [x] Close CIP after 1.16 fix verified; keep main Emukit-derived tests as the 1.20 guard

## Verification (2026-12-23)

Both halves of the design behave as specified.

- **1.16.1 (PyPI):** `HMC` on a plain `GPRegression` emits one `FutureWarning` naming the missing priors and samples. Emukit 0.5.1's `tests/` pass on it (439 passed).
- **`main` (1.20):** the same call raises `ValueError`. The Emukit-derived tests in `test_inference.py` (partial kernel prior raises and names `Gaussian_noise`; kernel prior with fixed noise samples; `require_priors=False` opts out) pass.
- **The expected break:** Emukit's `tests/` on `main` show 6 new failures against 1.16.1 (PR #1412): the integrated acquisitions and local penalization call `HMC(model)` without priors. This is the hard-fail this CIP scheduled for 1.20. Setting priors on the GPy model before wrapping it in `GPyModelWrapper` fixes it (checked). The migration guide and CHANGELOG name Emukit. Emukit therefore had a `FutureWarning` window on the 1.16 line (checked on 1.16.1).

## References

- Emukit compatibility run (2026-12-07) against GPy `1.16.0rc2`: unit 6 failures, integration 1 failure, notebook 1 failure — all MCMC prior gate.
- Commit introducing the hard gate: `5a24f10c` / PR [#1331](https://github.com/SheffieldML/GPy/pull/1331) (“Require priors for HMC/MH so transform Jacobians enter the target”).
- [CIP-0013](./cip0013.md) release ladder; [CIP-0010](./cip0010.md) Accept decision 3 on `mcmc`.
