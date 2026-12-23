---
author: Neil Lawrence
created: "2026-12-17"
id: "001E"
last_updated: "2026-12-18"
status: "Closed"
compressed: false
related_requirements:
- "0005"
related_cips:
- "0006"
- "0010"
- "001D"
tags:
- cip
- security
- serialization
- cwe-95
- release-1.16
title: "Safe resolution of serialized class names (replace eval in from_dict)"
---

# CIP-001E: Safe resolution of serialized class names (replace eval in from_dict)

> **Note**: CIPs describe HOW to achieve requirements (WHAT).
> This CIP implements [REQ-0005](../requirements/req0005_safe-saved-model-loading.md).

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved verbally (2026-12-17); proceed to patch and 1.16.1
- [x] In Progress - Actively being implemented
- [x] Implemented - Work complete, awaiting verification
- [x] Closed - Verified and complete
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Replace every `eval(<"class" from dict>)` used by JSON `from_dict` /
`load_model` with a shared helper that resolves only dotted `GPy.*`
identifiers via `getattr`, optionally checking `issubclass` against the
expected base. Add a thin `SECURITY.md` and ship the fix on `main` plus a
cherry-pick to `release/1.16` as **1.16.1**.

Addresses [#1397](https://github.com/SheffieldML/GPy/issues/1397) (CWE-95).

## Motivation

`Model.load_model` and nested `from_dict` methods pass the file's `"class"`
string to `eval`. A crafted model JSON can run arbitrary code while still
returning a normal-looking model. The JSON format is the documented portable
alternative to pickle, so users have no reason to treat a received
`model.json` as executable. The report is already public with a PoC; fix and
release quickly on the 1.16 line users install from PyPI.

## Detailed Description

### Attack surface

Eight call sites use the same pattern:

| Module | Expected base |
|--------|----------------|
| `GPy.core.model.Model` | `Model` |
| `GPy.kern.src.kern.Kern` | `Kern` |
| `GPy.likelihoods.likelihood.Likelihood` | `Likelihood` |
| `GPy.likelihoods.link_functions.GPTransformation` | `GPTransformation` |
| `GPy.core.mapping.Mapping` | `Mapping` |
| `GPy.inference.latent_function_inference.LatentFunctionInference` | `LatentFunctionInference` |
| `GPy.util.normalizer._Norm` | `_Norm` |
| `GPy.util.warping_functions.WarpingFunction` | `WarpingFunction` |

Legitimate serialized names are dotted paths under `GPy` (for example
`GPy.models.GPRegression`, `GPy.kern.RBF`), written by `to_dict`.

### Safe resolver

Add `GPy.util.serialization.resolve_gpy_class(class_path, expected_base)`:

1. Require `class_path` is a `str`.
2. Split on `.`; require at least two parts; first part must be exactly `GPy`.
3. Every part must be a Python identifier (`str.isidentifier()`), so
   expressions, imports, and attribute tricks fail closed.
4. Resolve with successive `getattr` starting from `import GPy`.
5. Require the result is a `type` and `issubclass(result, expected_base)`.
6. On any failure, raise `ValueError` with a clear message (no `eval`, no
   dynamic `__import__` of arbitrary modules).

One helper keeps the policy in one place for the eight call sites and any
future serializers.

### Security policy (future reports)

Add repository-root `SECURITY.md` stating supported lines for security fixes
and how to report privately (GitHub Security Advisories / private vulnerability
reporting preferred). This does not change handling of #1397 (already public).

### Release plan

| Line | Action |
|------|--------|
| `main` | Land the fix (this CIP) |
| `release/1.16` | Cherry-pick the serialization helper + call-site changes; bump to **1.16.1**; tag and publish |

`main` may carry additional schema-version machinery not present on 1.16; the
cherry-pick should be the helper module and the eight `eval` replacements (plus
tests / `SECURITY.md` as they apply). Version bump and changelog only on the
1.16 release branch for the patch release.

### Out of scope

- CoE retrospective (optional Class 0 after the patch ships)
- Pickle loading hardening (pickle remains unsafe by design; JSON is the
  supported portable path)
- Changing the on-disk schema or class-name strings written by `to_dict`

## Implementation Plan

1. **Requirement**: add REQ-0005 (WHAT).
2. **Helper**: `GPy/util/serialization.py` with `resolve_gpy_class`.
3. **Call sites**: replace `eval(...)` in the eight `from_dict` methods.
4. **Tests**: round-trip still works; malicious `"class"` raises and does not
   execute side effects (including a nested kernel `"class"` case).
5. **`SECURITY.md`**: thin reporting policy.
6. **Release**: cherry-pick to `release/1.16`, bump `1.16.1`, credit reporter
   on #1397 and in changelog.

## Backward Compatibility

- Models saved by GPy's own `save_model` / `to_dict` keep the same `"class"`
  strings and continue to load.
- Files that relied on `eval` of non-identifier expressions were never a
  supported API; they will raise `ValueError`.

## Testing Strategy

- Unit tests for `resolve_gpy_class` (valid paths, rejects expressions,
  wrong prefix, non-subclass).
- Integration: save/load GPRegression; poison top-level `"class"` and a nested
  kernel `"class"`; assert `ValueError` and no side-effect file from the PoC
  pattern.
- Existing golden-corpus / save-load tests remain green.

## Related Requirements

- [REQ-0005](../requirements/req0005_safe-saved-model-loading.md) — loading
  never executes attacker-controlled code
- Related: [REQ-0002](../requirements/req0002_saved-gpy1-models-load.md)
  (portable saved models); this CIP hardens the GPy1 load path those models use

## Implementation Status

- [x] REQ-0005 drafted
- [x] `resolve_gpy_class` helper
- [x] Eight `from_dict` call sites updated
- [x] Regression tests
- [x] `SECURITY.md`
- [x] Cherry-pick to `release/1.16` (#1400) and release GPy 1.16.1 (2026-12-18; published to PyPI, fix verified from the PyPI package)
- [x] Comment on #1397 with credit and fix reference
- [x] Record the CVE ID in `CHANGELOG.md` (CVE-2026-155914, assigned 2026-12-23)
- [ ] Add the CVE ID to the 1.16.1 GitHub release notes and to a GHSA if one is opened

## References

- https://github.com/SheffieldML/GPy/issues/1397
- Credit: Dilanka Kaushal Hewage (r3vpwnx)
- CWE-95: Improper Neutralization of Directives in Dynamically Evaluated Code
