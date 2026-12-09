# Saved-model fixtures

Generate under each baseline release (do **not** invent fixtures from a newer GPy).
Use a throwaway venv per version; run the maker with that venv’s Python from
outside the source tree so `import GPy` resolves to the installed release.

```bash
# 1.15.0 (Python 3.11 or 3.12)
uv venv -p 3.11 /tmp/gpy-rv-fix-1.15.0
VIRTUAL_ENV=/tmp/gpy-rv-fix-1.15.0 uv pip install "GPy==1.15.0" numpy scipy
(cd /tmp && /tmp/gpy-rv-fix-1.15.0/bin/python \
  "$OLDPWD/release_validation/persistence/make_fixtures.py" \
  --out "$OLDPWD/release_validation/persistence/fixtures/1.15.0")

# 1.14.2 / 1.13.2 — older releases import matplotlib at package import time
for ver in 1.14.2 1.13.2; do
  uv venv -p 3.11 /tmp/gpy-rv-fix-$ver
  VIRTUAL_ENV=/tmp/gpy-rv-fix-$ver uv pip install "GPy==$ver" numpy scipy matplotlib
  (cd /tmp && /tmp/gpy-rv-fix-$ver/bin/python \
    "$OLDPWD/release_validation/persistence/make_fixtures.py" \
    --out "$OLDPWD/release_validation/persistence/fixtures/$ver")
done
```

## Pickle load compatibility

Baseline pickles for `BayesianGPLVM`, `GPClassification`, and `SparseGPClassification`
previously failed to **load** on current GPy when classes gained attributes or
changed pickle state shape. Fixed via `__setstate__` shims on
`PSICOMP_RBF`/`PSICOMP_Linear`, `EP`, and `EPDTC` (plus list-tolerant
`VarDTC.__setstate__`). `EPDTC.__getstate__` now also persists EP fields so
**new** pickles round-trip cleanly.

`SparseGPClassification` fixtures from 1.13–1.15 still **load** but may not
match golden predictions: those pickles only stored VarDTC `limit`, so EP
sites are re-inferred on unpickle. Tracked in `KNOWN_PICKLE_PRED_DRIFT`
(`test_load_saved.py`). Prefer `to_dict` / `save_model` for long-lived
interchange across major boundaries (REQ-0002).
