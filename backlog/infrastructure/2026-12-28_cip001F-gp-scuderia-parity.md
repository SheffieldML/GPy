---
id: "2026-12-28_cip001F-gp-scuderia-parity"
title: "CIP-001F — gp-scuderia parity job against GPy 1.16.0"
status: "In Progress"
priority: "High"
created: "2026-12-28"
last_updated: "2026-12-29"
category: "infrastructure"
related_cips: ["001F", "0010"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- release-validation
- release-1.20
---

# Task: gp-scuderia parity job against GPy 1.16.0

## Description

Run gp-scuderia in CI to compare the checkout with GPy 1.16.0: the release validation
amendment in CIP-001F and the cross-version part of CIP-0010 Workstream C.

## Acceptance Criteria

- [x] Workflow compares the checkout with the stored `gpy@1.16.0` numbers
- [x] Workflow compares it with 1.16.0 at benchmark sizes
- [x] The job fails on a planted error
- [x] First run on GitHub passes (#1422)
- [x] Pin moved from a commit to gp-scuderia `v0.1.0`
- [ ] Run on rc1 and rc2

## Related

- CIP: 001F, 0010
- gp-scuderia CIP-0011 (numbered in that repository)

## Progress Updates

### 2026-12-28

Added `.github/workflows/gp-scuderia.yml`, pinned to a gp-scuderia commit. Its steps were run
locally on macOS: 11 of 11 stored models and 59 of 59 benchmark checks match. With 0.001 added
to the VarDTC log marginal in a scratch copy, 3 stored models and 15 benchmark checks fail.

Speed is not covered. The paired timing command does not exist in gp-scuderia yet.

### 2026-12-29

Pin moved to gp-scuderia `v0.1.0`. The job's steps run locally against `main` give the same
result: 11 of 11 stored models and 59 of 59 benchmark checks match. This release also makes a NaN
or infinite result always fail. It does not include paired or gradient timing.
