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

## Known pickle load breaks on current GPy

Recorded in `KNOWN_PICKLE_BREAKS` in `test_load_saved.py` (xfail, not silent skip):

| Baseline | Model | Note |
|----------|-------|------|
| 1.13.2 / 1.14.2 / 1.15.0 | `BayesianGPLVM` | `PSICOMP_RBF` lacks `chunk_size` |
| 1.13.2 | `GPClassification` | pickle state is not a dictionary |
| 1.13.2 | `SparseGPClassification` | `int()` / list mismatch |
| 1.14.2 / 1.15.0 | `SparseGPClassification` | `EPDTC` lacks `always_reset` |

These are useful findings for REQ-0002 / GPy2 migration notes. Prefer `to_dict` /
`save_model` for long-lived interchange where pickle cannot load.
