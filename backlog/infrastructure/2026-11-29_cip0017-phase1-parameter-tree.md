---
id: 2026-11-29_cip0017-phase1-parameter-tree
title: "CIP-0017 Phase 1 parameter tree behind the existing classes"
status: Ready
priority: Medium
created: "2026-11-29"
last_updated: "2026-11-29"
category: infrastructure
related_cips:
- "0017"
owner: Neil Lawrence
dependencies:
- 2026-11-29_cip0017-phase0-inventory
tags:
- backlog
- cip0017
- paramz
---

# Task: CIP-0017 Phase 1 parameter tree behind the existing classes

## Description

Build the parameter tree and its flatten/unflatten pair, and keep it in sync with paramz inside `Parameterized`. Phase 1 also runs the facade measurement that decides the mutable semantics (CIP-0017 decision 2).

## Acceptance Criteria

- [ ] Tree's flat vector equals `optimizer_array` bit-for-bit across the test suite
- [ ] Container is a GPy-owned class; no JAX import in the runtime path (decision 1)
- [ ] Facade benchmark on the largest sparse model recorded, and the replace versus write-through choice made from it (decision 2)

## Implementation Notes

The container must be importable without JAX. JAX pytree registration lives in the tests only.

## Related

- CIP: [CIP-0017](../../cip/cip0017.md)

## Progress Updates

### 2026-11-29

Created Ready when CIP-0017 was accepted.
