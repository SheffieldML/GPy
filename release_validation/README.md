# Release validation (CIP-001D)

Does code that people actually write against GPy still behave as under the
last release?

This suite is separate from `GPy/testing/` (unit tests) and
`numerical_stability/` (CIP-0011). It is too slow and too third-party-dependent
for everyday PR CI. Run it by hand, on `release/**`, on `v*rc*` tags, and
monthly (see `.github/workflows/release-validation.yml`).

## Layout

| Path | Role |
|------|------|
| `idioms/` | Harvested usage patterns vs committed baselines |
| `persistence/` | Models saved under older releases; load + predict |
| `downstream/` | Tier 1/2 dependent test suites (new failures only) |
| `compare.py` | Diff helper with fixed vs fitted tolerances |
| `conftest.py` | `release` marker, `--rv-baseline`, warnings toggle |

## Idioms

```bash
# Compare installed GPy against committed 1.15.0 baselines
uv run pytest release_validation/idioms release_validation/test_compare.py -m release -q

# Refresh a live aggregate (two installs), then diff
uv venv -p 3.12 /tmp/v115 && VIRTUAL_ENV=/tmp/v115 uv pip install "GPy==1.15.0"
uv venv -p 3.12 /tmp/v116 && VIRTUAL_ENV=/tmp/v116 uv pip install .
# run scripts under each env from outside the tree; see cip/cip001D/README.md
uv run python release_validation/compare.py \
  release_validation/idioms/baselines/1.15.0 /tmp/cand-baselines
```

Tolerances: **fixed** `rtol=1e-10`; **fitted** (after `optimize`) `rtol=1e-4`.

## Persistence

```bash
# Generate fixtures under an old release, then load under the candidate
uv run python release_validation/persistence/make_fixtures.py --out fixtures/1.15.0
uv run pytest release_validation/persistence -m release -q
```

## Downstream

```bash
uv run python release_validation/downstream/run_downstream.py \
  --packages release_validation/downstream/packages.toml \
  --baseline GPy==1.15.0 --candidate .
```

Reports only tests that pass on the baseline and fail on the candidate.

## Parity with GPy 1.16.0 (gp-scuderia)

`.github/workflows/gp-scuderia.yml` compares this tree with GPy 1.16.0 through
[gp-scuderia](https://github.com/SheffieldML/gp-scuderia). It covers log likelihoods,
predictions, gradients and the Bayesian GPLVM bound. Unlike the rest of this suite it also
runs on pull requests that change `GPy/`. To run the stored comparison locally, with
`<ref>` the `GP_SCUDERIA_REF` in the workflow:

```bash
uv sync
uv pip install "gp-scuderia @ git+https://github.com/SheffieldML/gp-scuderia@<ref>"
.venv/bin/gp-scuderia compare gpy --against gpy@1.16.0
```

A mismatch is an intended change, recorded in the release notes, or a bug. gp-scuderia is a
CI tool, not a GPy dependency.
