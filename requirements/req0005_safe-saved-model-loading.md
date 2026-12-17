---
id: "0005"
title: "Loading a saved model never executes attacker-controlled code"
status: "In Progress"
priority: "High"
created: "2026-12-17"
last_updated: "2026-12-17"
related_tenets:
- "community-driven-development"
stakeholders:
- "GPy users who load shared models"
- "GPy maintainers"
tags:
- security
- serialization
- cwe-95
---

# REQ-0005: Loading a saved model never executes attacker-controlled code

## Description

A user who loads a GPy JSON (or gzip-compressed JSON) saved model — including
one received from a collaborator, paper artefact, or repository — must not
execute arbitrary Python from fields in that file. Legitimate class names
written by `save_model` / `to_dict` continue to resolve and load.

**Why this matters**: The portable JSON format is documented as the safe
alternative to pickle. If `"class"` (or nested class fields) can run code via
`eval`, users who switched to JSON for safety are still exposed.

**Who benefits**: Anyone who loads shared models; maintainers answering
security reports.

## Acceptance Criteria

- [ ] No `from_dict` / `load_model` path evaluates a class string from the file
- [ ] Serialized class names that are valid dotted `GPy.*` identifiers still
      load and round-trip
- [ ] A crafted expression in `"class"` raises a clear error and does not run
      side effects
- [ ] Nested kernel, likelihood, link, mapping, inference, normalizer, and
      warping class fields use the same safe resolution
- [ ] A public security policy explains how to report the next vulnerability

## Notes

- Raised publicly as GitHub issue
  [#1397](https://github.com/SheffieldML/GPy/issues/1397) (CWE-95).
- Patch releases on supported lines (at least 1.16.x) should carry the fix;
  `main` must not reintroduce `eval` of file content.

## References

- Related tenet: [Community-Driven Development](../tenets/community-driven-development.md)
- Issue: https://github.com/SheffieldML/GPy/issues/1397
