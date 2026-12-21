---
id: "2026-12-21_cip001F-release-mechanics"
title: "CIP-001F — 1.20 release mechanics: version, tags, publisher, announcements"
status: "In Progress"
priority: "High"
created: "2026-12-21"
last_updated: "2026-12-21"
category: "infrastructure"
related_cips: ["001F", "0008", "0013"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- release
- release-1.20
---

# Task: 1.20 release mechanics

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Version, tagging and publishing steps for 1.20.0rc1 (2027-01-25), rc2 if
needed (2027-02-08) and 1.20.0 (2027-02-15), tagged from `main` per the
CIP-0013 branch table.

## Acceptance Criteria

- [x] `pyproject.toml`, `GPy/__version__.py`, `setup.cfg` (bumpversion `current_version`) and the `gpy` entry in `uv.lock` set to `1.20.0.dev0`
- [ ] PyPI trusted publisher names the `release` environment (open item in CIP-0008)
- [ ] CIP-0008 status reconciled (file says In Progress, `cip/README.md` says Closed)
- [ ] `1.20.0rc1` bump, tag `v1.20.0rc1`, wheels and sdist published, install smoke on a clean env
- [ ] Discussions post asking downstream maintainers (Emukit first) to test rc1
- [ ] `v1.20.0` tagged and published; `release/1.16` remains the 1.16.x maintenance branch
- [ ] Decide whether to cut `release/1.20` at rc1 (only if `main` must take GPy2 work during the soak)

## Related

- CIP: 001F, 0008, 0013

## Progress Updates

### 2026-12-21

Task created from CIP-001F with Ready status.

Version strings bumped to `1.20.0.dev0` (PEP 440 order: above 1.16.x, below `1.20.0rc1`). `uv lock --check` was already failing on `main` because of drifted third-party pins; only the `gpy` version line was edited in `uv.lock` and a full relock is left for the rc1 bump. Remaining criteria stay open.
