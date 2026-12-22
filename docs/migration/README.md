# Migrating from GPy 1 to GPy 2

This directory holds the GPy 1 side of the upgrade contract defined in
[CIP-0010](../../cip/cip0010.md). It grows alongside GPy 1.20 and will become
the GPy 2 migration guide once the successor release is ready.

## Release ladder

| Line | Status | Purpose |
|---|---|---|
| `1.16` (`release/1.16`) | Maintenance | Additive fixes and bug-fix backports; keeps Cython extensions. |
| `1.20` (`main`) | GPy 2-compatible GPy 1 | Pure NumPy/SciPy core, GPy-owned parameter tree, visible `FutureWarning`s for features not carried into GPy 2, versioned JSON serialisation, and golden-value parity corpus. |
| GPy 2 | Planned successor | Separate design CIP; parity verified against the GPy 1 golden-value corpus. |

Nothing user-facing is removed during GPy 1.x, except dead paths that cannot run
on supported dependencies (such as `scipy.weave`) and the Cython extensions, each of
which had a NumPy equivalent with the same results. Deprecated features continue
to work in GPy 1.20 and emit a `FutureWarning` (visible by default) for at least
one minor release before GPy 2's first stable release.

## Upgrading from 1.16 to 1.20

Most code runs unchanged. Check these, in order of how likely they are to affect you.
The [CHANGELOG](../../CHANGELOG.md) section "1.20.0" has the full list.

| If you use | What changes | What to do |
|---|---|---|
| `SparseGPRegression`, `SparseGPClassification`, `VarDTC`, `FITC`, `EPDTC` | The default factorisation is now `sparse_linalg="lq"`. Values agree with 1.16 to about 1e-9 relative on well-conditioned problems and can differ more on ill-conditioned ones. | To reproduce 1.16 numbers, pass `sparse_linalg="stable"`, for example `VarDTC(sparse_linalg="stable")`, or set `m.inference_method.sparse_linalg = "stable"`. |
| `EP`, `GPClassification` with EP | EP stops after 200 sweeps and warns (1.16: no limit). | Problems that converge are unchanged. If you see the warning, raise `max_iters` or check for separable data; `max_iters=np.inf` restores the old behaviour. |
| `HMC`, `HMC_shortcut`, `Metropolis_Hastings` | A `ValueError` unless every unfixed parameter has a prior. | Set priors (recipe below) or pass `require_priors=False`. |
| `unconstrain*` followed by `optimize` | The optimiser now sees the parameters without the removed transform; in 1.16 it used a stale cached vector. | Re-run and compare results. |
| `NegativeExponent`, `set_prior` after `Exponent` | `NegativeExponent` gradients are now correct; `Exponent` is kept when a positive prior is set. | Re-optimise models that used these. |
| `optimize(messages=True)` | The progress table is no longer one evaluation behind. | None. Parsers of the printed rows will see different numbers. |
| Builds from source, `[cython]` in `defaults.cfg` | The Cython extensions are removed; there is no build step. | Install with `pip install gpy`. Delete any `use_cython=True` arguments (see below). |
| Python 3.9 or 3.10, or 3.11.0 to 3.11.4 | Python 3.11.5 or later is required. | Upgrade Python. |

### Setting priors for MCMC

Sampling happens in the unconstrained space, and the transform Jacobian enters the
target density only through the prior. Without a prior the target is not a proper
posterior, so the samplers now refuse to start. Give every unfixed parameter a prior:

```python
import GPy

m = GPy.models.GPRegression(X, Y)
m.kern.variance.set_prior(GPy.priors.Gamma(2.0, 1.0))
m.kern.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0))
m.likelihood.variance.set_prior(GPy.priors.Gamma(2.0, 10.0))

hmc = GPy.inference.mcmc.HMC(m, stepsize=1e-2)
samples = hmc.sample(num_samples=1000, hmc_iters=20)
```

The error message lists the parameters that lack a prior. If you really want a flat
density in the unconstrained coordinates, pass `require_priors=False`.

Libraries that construct the sampler for you cannot pass `require_priors`. Set the
priors on the GPy model before you hand it over. Emukit is the known case: its
`IntegratedHyperParameterAcquisition`, and local penalization, which uses it, call
`HMC` on your model, so with 1.20 they raise until the model carries priors. Setting
priors on the `GPRegression` before wrapping it in `GPyModelWrapper` is enough.

### Warnings you will now see

Deprecated features emit a `FutureWarning`, which Python shows by default. They are
informational in 1.20: the features still work. To keep a test suite quiet while you
migrate, filter by message, not by category, so that new warnings stay visible:

```python
import warnings

warnings.filterwarnings("ignore", message="GPy.Param is deprecated", category=FutureWarning)
```

`import GPy` no longer hides `DeprecationWarning`, so warnings raised by your own
dependencies may also appear for the first time under `python -W default` or pytest.

## What is deprecated and why

The authoritative table of every user-facing deprecation, its replacement, and
its GPy 2 status lives in [DEPRECATIONS.md](../../DEPRECATIONS.md) and is
enforced in CI by `GPy/testing/test_deprecation_helper.py`.

Major groups deprecated in GPy 1.20:

- **paramz-facing base classes and helpers** (`GPy.Param`, `GPy.Parameterized`,
  `GPy.ObsAr`, `Pickleable.pickle`, `Parameterized.save`,
  `GPy.core.parameterization.paramz_load`): GPy 1.20 owns its parameter tree
  and transformations directly (CIP-0017); GPy 2 uses plain arrays in a
  functional parameter tree.
- **Legacy MPI and PyCUDA GPU paths** (`mpi_comm=...`, `Kern(..., useGPU=True)`,
  `VarDTC_minibatch`, `GPy.util.gpu_init`, `GPy.util.linalg_gpu`,
  `PSICOMP_RBF_GPU`, `PSICOMP_SSRBF_GPU`): unmaintained third-party wrappers
  replaced in GPy 2 by backend-level execution semantics.
- **Interactive matplotlib latent-space visualisers**
  (`GPy.plotting.matplot_dep.visualize`): moved to
  [vidden](https://github.com/lawrennd/vidden). Static GPy plots (`plot`,
  `plot_latent`, `plot_confidence`) remain unchanged.

## Guides

- [Converting saved models (pickle to versioned JSON)](saved-models.md)
- [Writing forward-compatible custom kernels](custom-kernels.md)

## Verification contract

- **Public API inventory:** [API_INVENTORY.txt](../../API_INVENTORY.txt) records
  the GPy 1 public API surface and is checked in CI.
- **Golden-value corpus:** `GPy/testing/fixtures/golden_corpus/` stores
  fixed-parameter value-parity and post-optimisation parity oracles (`.npz` +
  `.json` metadata with recorded tolerances) for canonical models. Any GPy 2
  compatibility layer must match these numbers within the recorded tolerances.
