# CIP-001D supporting material

Evidence for [CIP-001D](../cip001D.md). These files are the survey and the
prototype; the production suite will live in `release_validation/`.

## survey/

| File | What it is |
|---|---|
| `downstream_dependents.tsv` | Packages that depend on GPy, checked by shallow clone and grep, with tier |
| `gpy_api_census.tsv` | GitHub code-search file counts per GPy API (2026-12-08) |
| `census_queries.txt` | The queries behind the census |
| `run_census.sh` | Re-runs the census (needs authenticated `gh`) |

## idioms/

| File | What it is |
|---|---|
| `idioms.py` | 25 usage idioms; prints one JSON document of results and warnings |
| `compare_idioms.py` | Diffs two result files; exits 1 on a regression |
| `probe_sparse.py` | Fixed-parameter vs fitted comparison for sparse and exact GPs |
| `results_1.15.0.json`, `results_release-1.16.json` | Outputs of the first run |

Reproduce:

```bash
uv venv -p 3.12 /tmp/v115 && VIRTUAL_ENV=/tmp/v115 uv pip install "GPy==1.15.0"
uv venv -p 3.12 /tmp/v116 && VIRTUAL_ENV=/tmp/v116 uv pip install .
(cd /tmp && /tmp/v115/bin/python -I "$OLDPWD/cip/cip001D/idioms/idioms.py" > base.json)
(cd /tmp && /tmp/v116/bin/python -I "$OLDPWD/cip/cip001D/idioms/idioms.py" > cand.json)
python cip/cip001D/idioms/compare_idioms.py /tmp/base.json /tmp/cand.json
```

Run from outside the source tree (as above) so that the installed GPy is
imported rather than the checkout.
