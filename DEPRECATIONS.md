# Deprecations

GPy 1 deprecates user-facing features with a `FutureWarning` (visible by
default) for at least one minor release before removal or before GPy2's first
stable release (CIP-0010, REQ-0003). Each warning comes from
`GPy.util.deprecation.warn_deprecated` and names either a replacement or
"not carried into GPy2 (see CIP-0010)".

Rules:

- A deprecation is a row in `GPy/util/deprecation.py` (`REGISTRY`) and a row in
  the table below. `GPy/testing/test_deprecation_helper.py` fails if they differ.
- Code that cannot run on supported dependencies (for example `scipy.weave`)
  is removed without a deprecation window.
- The table is regenerated with
  `python -c "from GPy.util.deprecation import render_table; print(render_table())"`.

<!-- BEGIN DEPRECATIONS TABLE -->
| Feature | Visible since | Replacement | GPy2 status |
|---|---|---|---|
| `GPy.core.parameterization.priors.gamma_from_EV` | 1.20 | Gamma.from_EV | replaced |
| `GPy.util.gpu_init` | 1.20 | - | not carried |
| `initialize_latent(init='empirical_samples')` | 1.20 | 'random' | replaced |
| `Kern.plot` | 1.20 | Kern.plot_covariance | replaced |
| `GPy.kern.src.lfm1.LFM1` | 1.20 | GPy.kern.EQ_ODE1 | replaced |
| `GPy.util.linalg_gpu` | 1.20 | - | not carried |
| `mpi_comm=...` | 1.20 | - | not carried |
| `GPy.ObsAr` | 1.20 | numpy.ndarray | replaced |
| `GPy.Param` | 1.20 | - | not carried |
| `GPy.util.misc.param_to_array` | 1.20 | param.values | replaced |
| `GPy.Parameterized` | 1.20 | - | not carried |
| `Parameterized.save` | 1.20 | Model.save_model | replaced |
| `GPy.core.parameterization.paramz_load` | 1.20 | GPy.load | replaced |
| `Using the vendored paramz module (paramz.*)` | 1.20 | - | not carried |
| `Pickleable.pickle` | 1.20 | Model.save_model | replaced |
| `GP.predict_wishard_embedding` | 1.20 | GP.predict_wishart_embedding | replaced |
| `GPy.kern.src.psi_comp.rbf_psi_gpucomp.PSICOMP_RBF_GPU` | 1.20 | - | not carried |
| `GPy.kern.src.psi_comp.ssrbf_psi_gpucomp.PSICOMP_SSRBF_GPU` | 1.20 | - | not carried |
| `opt_SCG(max_f_eval=...)` | 1.20 | max_iters | replaced |
| `StateSpace(use_cython=True)` | 1.20 | the default (use_cython=False) | replaced |
| `GPy.examples.stick_explorer_spike` | 1.20 | vidden.explore (https://github.com/lawrennd/vidden) | replaced |
| `Kern(..., useGPU=True)` | 1.20 | - | not carried |
| `GPy.inference.latent_function_inference.VarDTC_minibatch` | 1.20 | - | not carried |
| `VerboseOptimization.finish` | 1.20 | nothing (finishing is automatic) | replaced |
| `GPy.plotting.matplot_dep.visualize` | 1.20 | vidden (https://github.com/lawrennd/vidden) | replaced |
<!-- END DEPRECATIONS TABLE -->
