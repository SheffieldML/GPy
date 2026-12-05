# Lynguine Backlog Index

This file provides an overview of all current backlog items organized by category and status.

## Documentation

### Ready

- [Latent explorer example notebook and serve notes](documentation/2026-10-26_latent-explorer-example-docs.md)

- [Sync GPy dataset resource URLs with pods / datasets_mirror](documentation/2026-10-25_sync-dataset-resource-urls.md)


### In Progress

*No tasks currently in_progress.*


### Proposed

- [Optional demos for the October 2026 maintenance batch](documentation/2026-10-07_october-2026-demos.md)


## Infrastructure

### Ready

- [CIP-000D — deprecate orphaned LFM1 kernel and schedule removal](infrastructure/2026-11-13_cip000D-deprecate-lfm1.md)

- [Design parameter tying framework for GPy multioutput kernels](infrastructure/2025-08-15_parameter-tying-framework.md)


### In Progress

- [CIP-000E — Cholesky Murray blocked soak and multicore confirmation](infrastructure/2026-11-16_cip000E-cholesky-murray-soak.md)

- [Deprecate matplotlib visualize LVM callbacks](infrastructure/2026-10-26_deprecate-matplotlib-visualize.md)

- [CIP-0008 — rename default branch devel to main](infrastructure/2026-10-24_cip0008-rename-default-main.md)

- [Packaging residuals — matplotlib import coupling and arm64 Cython wheels](infrastructure/2026-10-11_packaging-residuals-matplotlib-arm64.md)


### Proposed

- [Remove the unused LaplaceBlock class (dead code, no deprecation window)](infrastructure/2026-11-30_remove-laplace-block.md)


## Features

### Ready

- [Port stick, oil, and faces LVM demos to explore](features/2026-10-26_port-lvm-demos-to-explore.md)

- [Plotly skeleton view and drop VPython](features/2026-10-26_plotly-skeleton-drop-vpython.md)


### In Progress

- [Optional chunked / threaded RBF (and linear) psi-statistics](features/2026-11-13_chunked-threaded-rbf-psi.md)

- [Create MATLAB comparison framework for LFM kernel validation](features/2025-08-15_matlab-comparison-framework.md)


### Proposed

- [Implement a block Laplace inference for multi-latent likelihoods (replacing LaplaceBlock)](features/2026-11-30_block-laplace-inference.md)

- [Add a softmax (multinomial) likelihood for K-class classification](features/2026-11-30_softmax-multiclass-likelihood.md)

- [Add per-output delay parameter delta to EQ_ODE1 (matching GPmat SIM)](features/2026-11-29_eq-ode1-delay-parameter.md)

- [Feature request inventory (champion before implementing)](features/2026-10-11_feature-request-inventory.md)


## Bugs

### Ready

*No tasks currently ready.*


### In Progress

*No tasks currently in_progress.*


### Proposed

- [drosophila_knirps uses Python 2 float division and pandas Series[:, None]](bugs/2026-12-04_drosophila-knirps-py3-slices.md)

- [LogisticBasisFuncKernel.update_gradients_full has swapped operands and missing variance factor for X2 != None](bugs/2026-11-30_logistic-basis-func-cross-grad-bugs.md)


---

## Recently Completed Tasks

- [get_which_data_rows/ycols crash when which is an ndarray (compare to \](bugs/2026-12-03_plot-which-data-rows-ndarray.md)

- [CIP-0010 deprecate the MPI and GPU psi-statistics paths](infrastructure/2026-11-28_cip0010-deprecate-mpi-gpu.md)

- [CIP-0016 Phase 3 — standard periodic kernel ops (first kernel family)](infrastructure/2026-11-30_cip0016-phase3-standard-periodic.md)

- [CIP-0017 Phase 4g: index operations off paramz for GP, HeteroscedasticGaussian and SSGPLVM](infrastructure/2026-11-30_cip0017-phase4g-index-operations.md)

- [CIP-0017 Phase 5a (1.20): FutureWarning on paramz-facing public names](infrastructure/2026-11-30_cip0017-phase5a-deprecate-paramz-names.md)


## Recently Abandoned Tasks

- [Add GPy.plotting.explore module and optional extra](features/2026-10-26_explore-module-optional-extra.md)
