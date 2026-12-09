# Idiom provenance (CIP-001D)

Each idiom is written from a **pattern** observed in public code, not copied
from a source file (licences vary). Census queries and file counts live in
[`cip/cip001D/survey/`](../../cip/cip001D/survey/).

| Idiom | Pattern | Survey / risk driver |
|-------|---------|----------------------|
| `basic_regression` | build, optimise, predict | `GPRegression` + `RBF` dominate |
| `inplace_X_mutation_cache` | `set_XY` subset and back | BO loops; Stage 3 cache |
| `param_assignment_then_predict` | lengthscale / noise assign then predict | Stage 3 invalidation |
| `param_array_bulk_write_and_update` | `m[:]`, `param_array[:]`, `optimizer_array` | census param_array / optimizer_array |
| `custom_kernel_with_cache_this` | `Kern` + `Cache_this` | subclassing + cache |
| `custom_parameterized_model` | `link_parameter` / `parameters_changed` | `link_parameter` ~1.8k files |
| `paramz_direct_imports` | `from paramz import …` | CIP-000F routing |
| `gpy_util_caching_import` | legacy `GPy.util.caching` | absent in 1.15 and 1.16 |
| `sparse_regression` | `SparseGPRegression` | 424 files |
| `float_of_sparse_log_likelihood` | `float(m.log_likelihood())` | NumPy 2.5 papercut |
| `classification_ep` | `GPClassification` + EP | 236 |
| `coregionalized` | ICM + `Y_metadata` | 132 |
| `bayesian_gplvm` | short BayesianGPLVM | PyDeepGP |
| `hmc_full_priors` / `hmc_mixed_priors` | HMC with a prior on every unfixed parameter | correct MCMC usage (CIP-001B hard gate on main) |
| `priors_and_constraints` | bounds, prior, fixed noise | `set_prior` |
| `optimize_restarts` | restarts | 912 |
| `pickle_roundtrip` / `to_dict_roundtrip` | save/load | saving |
| `predictive_gradients_and_samples` | gradients / samples / quantiles | prediction API |
| `normalizer_and_mean_function` | normalizer + Linear mean | common |
| `kernel_algebra_and_active_dims` | product / sum / ARD / active_dims | kernel algebra |
| `heteroscedastic` | per-point noise | 70 |
| `warped_gp` | `WarpedGP` | 99 |
| `regex_param_access_and_print` | regex set / `str(m)` | ubiquitous |

Phase 2 will add URLs for sampled census hits that motivated new idioms.
