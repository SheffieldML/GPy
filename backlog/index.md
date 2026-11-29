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

- [CIP-0010 deprecate the MPI and GPU psi-statistics paths](infrastructure/2026-11-28_cip0010-deprecate-mpi-gpu.md)

- [CIP-000D — deprecate orphaned LFM1 kernel and schedule removal](infrastructure/2026-11-13_cip000D-deprecate-lfm1.md)

- [Design parameter tying framework for GPy multioutput kernels](infrastructure/2025-08-15_parameter-tying-framework.md)


### In Progress

- [CIP-000E — Cholesky Murray blocked soak and multicore confirmation](infrastructure/2026-11-16_cip000E-cholesky-murray-soak.md)

- [Deprecate matplotlib visualize LVM callbacks](infrastructure/2026-10-26_deprecate-matplotlib-visualize.md)

- [CIP-0008 — rename default branch devel to main](infrastructure/2026-10-24_cip0008-rename-default-main.md)

- [Packaging residuals — matplotlib import coupling and arm64 Cython wheels](infrastructure/2026-10-11_packaging-residuals-matplotlib-arm64.md)


### Proposed

*No tasks currently proposed.*


## Features

### Ready

- [Port stick, oil, and faces LVM demos to explore](features/2026-10-26_port-lvm-demos-to-explore.md)

- [Plotly skeleton view and drop VPython](features/2026-10-26_plotly-skeleton-drop-vpython.md)


### In Progress

- [Optional chunked / threaded RBF (and linear) psi-statistics](features/2026-11-13_chunked-threaded-rbf-psi.md)

- [Create MATLAB comparison framework for LFM kernel validation](features/2025-08-15_matlab-comparison-framework.md)


### Proposed

- [Add per-output delay parameter delta to EQ_ODE1 (matching GPmat SIM)](features/2026-11-29_eq-ode1-delay-parameter.md)

- [Feature request inventory (champion before implementing)](features/2026-10-11_feature-request-inventory.md)


## Bugs

### Ready

*No tasks currently ready.*


### In Progress

*No tasks currently in_progress.*


### Proposed

- [MRD shared-latent MiniBatch wiring ELBO slightly below fresh views](bugs/2026-11-20_mrd-shared-latent-elbo.md)


---

## Recently Completed Tasks

- [Priorizable.set_prior unconditionally overwrites existing compatible parameter transforms](bugs/2026-11-29_set-prior-overwrites-transform.md)

- [EQ_ODE1 lnDifErf has a sign error when 0 < z1 < z2, zeroing K_fu and Kdiag](bugs/2026-11-29_eq-ode1-lndiferf-sign-bug.md)

- [Laplace mode finding fails with scipy BracketError during hyperparameter optimisation](bugs/2026-11-28_laplace-brent-bracket-failure.md)

- [CIP-0016 Phase 1 — sparse probe (CIP-0010 experiment 2)](infrastructure/2026-11-28_cip0016-phase1-sparse-probe.md)

- [CIP-0016 Phase 2 — kernel-agnostic VarDTC ops with gradients, then delegate](infrastructure/2026-11-28_cip0016-phase2-vardtc-ops-delegation.md)


## Recently Abandoned Tasks

- [Add GPy.plotting.explore module and optional extra](features/2026-10-26_explore-module-optional-extra.md)
