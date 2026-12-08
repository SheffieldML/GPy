---
author: "Neil Lawrence"
created: "2026-12-07"
id: "001C"
last_updated: "2026-12-07"
status: "In Progress"
compressed: false
related_requirements: []
related_cips: ["000D"]
tags:
- cip
- kern
- periodic
- aperiodic
- peerj
title: "Upstream AperiodicMatern32/52 kernels (PeerJ CS 2:e50)"
---

# CIP-001C: Upstream AperiodicMatern32/52 kernels (PeerJ CS 2:e50)

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved via notebook CIP-000B Phase 3 plan
- [x] In Progress - Actively being implemented
- [ ] Implemented - Work complete, awaiting verification
- [ ] Closed - Verified and complete
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Add `GPy.kern.AperiodicMatern32` and `GPy.kern.AperiodicMatern52` as the
RKHS complements of the existing `PeriodicMatern32/52` kernels
(`k_a = k - k_p`), with gradient checks, `to_dict` / `from_dict`, and a PeerJ
citation in the docstrings.

This is Phase 3 of SheffieldML/notebook [CIP-000B](https://github.com/SheffieldML/notebook/blob/main/cip/cip000B.md)
(PeerJ periodic-kernel supplement refresh). The notebook tree already ships a
local helper (`compbio/periodic/aperiodic_matern.py`) with a
`load_aperiodic_classes()` preference for upstream `GPy.kern` when present.

## Motivation

- Notebook CIP-000B Phases 1–2 landed the PeerJ supplements and a consolidated
  modern notebook that still vendors `AperiodicMatern*` locally.
- GPy already exposes `PeriodicMatern32/52`; the aperiodic complements belong
  beside them so teaching notebooks and users do not need a repo-local helper.
- Keeps the scientific API aligned with Durrande et al. (2016).

## Detailed Description

### Maths / API

For 1-D inputs, with the same hyperparameters as `PeriodicMatern*`:

\[
k_a(x,x') = k_{\nu}(x,x') - k_{p,\nu}(x,x')
\]

where \(k_\nu\) is Matérn \(\nu=3/2\) or \(5/2\) and \(k_{p,\nu}\) is the
corresponding periodic subspace kernel already in GPy.

Constructor kwargs mirror `PeriodicMatern*`: `variance`, `lengthscale`,
`period`, `n_freq`, `lower`, `upper`, `active_dims`, `name`.

Gradients accumulate from the whole-kernel and periodic-kernel contributions
(periodic term enters with a minus sign).

### Design choices

- **Composition, not a third Gram formula.** Reuse `Matern*` + `PeriodicMatern*`
  rather than duplicating the Fourier / Gram machinery. Matches the notebook
  helper that has been smoke-tested against the PeerJ demos.
- **Serialization.** Implement `to_dict` / `_build_from_input_dict` with class
  paths `GPy.kern.AperiodicMatern32/52`, persisting `n_freq` / `lower` /
  `upper` like the periodic family.
- **No break.** Additive API only.

## Implementation Plan

1. Add classes to `GPy/kern/src/periodic.py`; export from `GPy.kern`.
2. Unit tests: gradient check + `K == Matern - Periodic` identity + dict round-trip.
3. After merge: notebook CIP-000B can rely on upstream via
   `load_aperiodic_classes()` (already coded); close notebook Phase 3 task.

## Backward Compatibility

Additive. Existing `PeriodicMatern*` behaviour unchanged. Notebook local helper
remains as fallback until GPy ships a release containing these classes.

## Testing Strategy

- `test_aperiodic_matern_family` in `GPy/testing/test_kernel.py`.
- Manual import: `from GPy.kern import AperiodicMatern32, AperiodicMatern52`.

## Related Requirements

No formal GPy requirement ID yet; tracks notebook CIP-000B Phase 3 and sits
beside CIP-000D kernel-coverage work.

## Implementation Status

- [x] CIP written
- [x] `AperiodicMatern32` / `AperiodicMatern52` in `periodic.py` + exports
- [x] Unit tests added
- [x] Tests green on CI / local pytest
- [ ] Notebook CIP-000B Phase 3 marked done after a GPy release or editable install

## References

- Durrande, N., Hensman, J., Rattray, M., Lawrence, N. D. (2016). Detecting
  periodicities with Gaussian processes. *PeerJ Computer Science* 2:e50.
  https://doi.org/10.7717/peerj-cs.50
- SheffieldML/notebook CIP-000B; `compbio/periodic/aperiodic_matern.py`
- `GPy.kern.PeriodicMatern32`, `PeriodicMatern52`
