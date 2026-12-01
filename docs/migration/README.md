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

Nothing user-facing is removed during GPy 1.x (except dead paths that cannot run
on supported dependencies, such as `scipy.weave`). Deprecated features continue
to work in GPy 1.20 and emit a `FutureWarning` (visible by default) for at least
one minor release before GPy 2's first stable release.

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
