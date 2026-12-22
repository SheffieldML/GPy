# Converting Saved Models (Pickle to Versioned JSON)

A future GPy 2 cannot be assumed to unpickle GPy 1 objects directly, because
pickle files encode internal Python module paths and class layouts. The
supported migration format is **versioned JSON** via `to_dict()` /
`save_model()`.

## Converting existing pickles under GPy 1.20

Load your legacy pickle with `GPy.load` and re-save it as versioned JSON (or
compressed `.zip` JSON):

```python
import json
import GPy

# 1. Load the legacy pickle under GPy 1.20
model = GPy.load("legacy_model.pickle")

# 2. Save as versioned JSON (writes "model.json" or "model.zip")
model.save_model("model", compress=False, save_data=True)
# or compressed:
model.save_model("model", compress=True, save_data=True)

# Or inspect / write the dictionary directly:
payload = model.to_dict(save_data=True)
assert payload["schema_version"] == 1
with open("model.json", "w", encoding="utf-8") as f:
    json.dump(payload, f)
```

Reloading under GPy 1.20:

```python
import GPy

model = GPy.core.model.Model.load_model("model.json")
# or from an in-memory dictionary:
model = GPy.core.model.Model.from_dict(payload)
```

## Files written by GPy 1.16

- **JSON from 1.16** has no `schema_version` key and loads unchanged.
- **Pickles from 1.16** record some class paths under `paramz.*`. Load them with
  `GPy.load`, which is silent. Calling `pickle.load` on them yourself works but emits a
  `FutureWarning`, because the `paramz` module name is not carried into GPy 2.
- **Sparse models.** A saved `VarDTC` or `EPDTC` that predates the `sparse_linalg`
  setting loads as `"stable"`, so its results match what you saved. New files record the
  setting, and a model you build in 1.20 uses `"lq"`. If you need a 1.20 model to
  reproduce a 1.16 result, construct it with `sparse_linalg="stable"`.
- **Jitter.** `ExactGaussianInference.to_dict()` records `jitter`, and
  `VarDTC.to_dict()` records `const_jitter`, so a saved model keeps the value it was
  fitted with.
- **Tied parameters** written by 1.20 (`tied_parameters`) need 1.20 or later to load.

Treat a `model.json` or `model.zip` from an untrusted source as hostile if it was ever
loaded with GPy 1.16.0 or earlier: those versions evaluated the `"class"` field. GPy
1.16.1 and 1.20 accept only `GPy.*` classes and raise `ValueError` otherwise.

## Omitting training data (`save_data=False`)

If your training data is stored separately, pass `save_data=False` when saving
and supply `data` when reloading:

```python
model.save_model("model_no_data", compress=False, save_data=False)

# For GPRegression / SparseGPRegression / GPClassification:
reloaded = GPy.core.model.Model.load_model("model_no_data.json", data=(X, Y))

# For GPLVM (latent X is saved as a model parameter; supply observed Y):
reloaded_lvm = GPy.core.model.Model.load_model("gplvm_no_data.json", data=Y)
```

## Schema version contract

- `GPy.core.model.Model.SCHEMA_VERSION` is frozen at `1` for GPy 1.20.
- Every dictionary produced by `to_dict()` includes `"schema_version": 1`.
- Pre-versioned GPy 1.x JSON dictionaries (without a `"schema_version"` key)
  continue to load in `Model.from_dict()`.
- Dictionaries with an unsupported or future `schema_version` raise
  `ValueError`.

## First-pass supported models

The following models are covered by the CIP-0010 golden-value corpus and tested
in CI for full `to_dict` / `from_dict` and `save_model` / `load_model`
round-trips:

- `GPy.models.GPRegression` (isotropic, ARD, Matérn, sum/product kernels)
- `GPy.models.SparseGPRegression` (VarDTC)
- `GPy.models.GPClassification` (EP + Bernoulli)
- `GPy.models.GPLVM`
- `GPy.core.GP`, `GPy.models.SparseGPClassification`, `GPy.models.WarpedGP`

Avoid `Pickleable.pickle()` and `Parameterized.save(..., ftype="HDF5")`, both of
which emit `FutureWarning` in GPy 1.20 (the HDF5 stub saves only raw parameter
arrays, not constraints, priors, or ties).
