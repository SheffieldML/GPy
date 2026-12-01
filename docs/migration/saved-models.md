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
