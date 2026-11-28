---
id: 2026-11-28_cip0010-remove-scipy-weave
title: "CIP-0010 remove dead scipy.weave path"
status: Ready
priority: Medium
created: "2026-11-28"
last_updated: "2026-11-28"
category: infrastructure
related_cips:
- "0010"
owner: Neil Lawrence
dependencies: []
tags:
- backlog
- cip0010
- dead-code
---

# Task: CIP-0010 remove dead scipy.weave path

## Description

Remove the `[weave]` section from `GPy/defaults.cfg` and the `scipy.weave` references in `GPy/util/misc.py`. The path cannot import on any supported SciPy, so no behaviour changes. Add a CHANGELOG entry.

## Acceptance Criteria

- [ ] No `weave` references remain in `GPy/` or packaging
- [ ] Full `GPy/testing` suite green
- [ ] CHANGELOG entry added

## Implementation Notes

Allowed by the CIP-0010 policy exception for code that cannot run. Currently found in `GPy/defaults.cfg` and `GPy/util/misc.py`.

## Related

- CIP: 0010

## Progress Updates

### 2026-11-28

Task created Ready after CIP-0010 Accept.
