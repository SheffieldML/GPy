---
id: 2026-11-29_cip0017-phase4d-messages-callback
title: "CIP-0017 Phase 4d: progress callback instead of observers for messages"
status: Ready
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
dependencies:
- 2026-11-29_cip0017-phase4c-cache-this-redesign
owner: Neil Lawrence
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 4d: progress callback instead of observers for messages

## Description

`optimize(messages=True)` passes a plain progress callback into `VerboseOptimization`. GPy's own code no longer calls `add_observer` (CIP-0017 Phase 4 decision 1). `parameters_changed` stays as the documented override hook (decision 2).

## Acceptance Criteria

- [ ] `optimize(messages=True)` output is unchanged for the existing tests
- [ ] GPy's own code makes no `add_observer` calls
- [ ] Subclasses overriding `parameters_changed` still work (test)

## Implementation Notes

Phase 4 decisions 1 and 2.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 Phase 4 was split into tasks 4a to 4e.
