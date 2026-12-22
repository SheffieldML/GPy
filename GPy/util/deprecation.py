"""One helper for user-facing deprecations (CIP-0010 / REQ-0003).

Every deprecation is a row in ``REGISTRY``. ``warn_deprecated(key)`` emits a
``FutureWarning`` (visible by default, unlike ``DeprecationWarning``) with a
consistent message that names a replacement or says the feature is not carried
into GPy2. ``DEPRECATIONS.md`` at the repository root holds the same table;
``test_deprecation_helper`` fails if the two drift apart.

``FutureWarning`` is shown once per call site by Python's default warning
filter, so the helper does not keep its own "already warned" state.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass


@dataclass(frozen=True)
class Deprecation:
    """One deprecated entry point."""

    key: str
    feature: str
    since: str  # first GPy release that warns visibly
    replacement: str | None = None  # None means "not carried into GPy2"
    detail: str = ""

    @property
    def gpy2_status(self) -> str:
        return "replaced" if self.replacement else "not carried"

    def message(self) -> str:
        if self.replacement:
            text = f"{self.feature} is deprecated since GPy {self.since}; use {self.replacement} instead."
        else:
            text = f"{self.feature} is deprecated since GPy {self.since}; not carried into GPy2 (see CIP-0010)."
        return f"{text} {self.detail}".rstrip()


_ENTRIES = (
    Deprecation("kern-plot", "Kern.plot", "1.20", "Kern.plot_covariance"),
    Deprecation("init-empirical-samples", "initialize_latent(init='empirical_samples')", "1.20", "'random'"),
    Deprecation("param-to-array", "GPy.util.misc.param_to_array", "1.20", "param.values"),
    Deprecation(
        "verbose-optimization-finish",
        "VerboseOptimization.finish",
        "1.20",
        "nothing (finishing is automatic)",
    ),
    Deprecation("scg-max-f-eval", "opt_SCG(max_f_eval=...)", "1.20", "max_iters"),
    Deprecation(
        "state-space-use-cython",
        "StateSpace(use_cython=True)",
        "1.20",
        "the default (use_cython=False)",
        "The compiled state-space code was removed in 1.20 (CIP-000E), so the argument has no effect and the "
        "NumPy implementation is always used.",
    ),
    Deprecation("gamma-from-ev", "GPy.core.parameterization.priors.gamma_from_EV", "1.20", "Gamma.from_EV"),
    Deprecation(
        "predict-wishard-embedding",
        "GP.predict_wishard_embedding",
        "1.20",
        "GP.predict_wishart_embedding",
        "The old name is a misspelling.",
    ),
    Deprecation(
        "visualize-module",
        "GPy.plotting.matplot_dep.visualize",
        "1.20",
        "vidden (https://github.com/lawrennd/vidden)",
        "Interactive latent-space viewers (lvm, lvm_dimselect, image_show, vector_show, "
        "stick_show, skeleton_show, data_play) rely on matplotlib GUI callbacks that do "
        "not work reliably on macOS or Jupyter, and interactive visualisation does not "
        "belong in the core inference library. Static GPy plots (plot, plot_latent, "
        "plot_confidence) are unchanged. "
        "Comments welcome: https://github.com/SheffieldML/GPy/discussions/1252",
    ),
    Deprecation(
        "stick-explorer-spike",
        "GPy.examples.stick_explorer_spike",
        "1.20",
        "vidden.explore (https://github.com/lawrennd/vidden)",
        "Run `panel serve examples/stick.py --show` in that repository.",
    ),
    Deprecation(
        "param-class",
        "GPy.Param",
        "1.20",
        None,
        "GPy2 uses plain arrays in a parameter tree (see CIP-0017).",
    ),
    Deprecation(
        "parameterized-class",
        "GPy.Parameterized",
        "1.20",
        None,
        "GPy2 uses functional parameter trees rather than mutable Parameterized subclasses (see CIP-0017).",
    ),
    Deprecation("obsar-class", "GPy.ObsAr", "1.20", "numpy.ndarray"),
    Deprecation(
        "lfm1-kernel",
        "GPy.kern.src.lfm1.LFM1",
        "1.20",
        "GPy.kern.EQ_ODE1",
        "LFM1 is untested and superseded: EQ_ODE1 is the LFM1/SIM kernel and EQ_ODE2 the LFM2/DISIM kernel "
        "(CIP-0001). The module is removed in GPy2.",
    ),
    Deprecation(
        "paramz-module",
        "Using the vendored paramz module (paramz.*)",
        "1.20",
        None,
        "GPy 1.x ships a private copy of paramz and registers it under the name `paramz`; "
        "GPy2 has no paramz. Import parameter classes and transformations from GPy, and use "
        "GPy.load and Model.save_model for saved models (see CIP-0017).",
    ),
    Deprecation("pickleable-pickle", "Pickleable.pickle", "1.20", "Model.save_model"),
    Deprecation("paramz-load", "GPy.core.parameterization.paramz_load", "1.20", "GPy.load"),
    Deprecation(
        "parameterized-save-hdf5",
        "Parameterized.save",
        "1.20",
        "Model.save_model",
        "The HDF5 stub only saves raw parameter arrays, not constraints, priors or ties.",
    ),
    Deprecation(
        "mpi-comm",
        "mpi_comm=...",
        "1.20",
        None,
        "MPI parallelisation across sparse GP models is not carried into GPy2.",
    ),
    Deprecation(
        "use-gpu",
        "Kern(..., useGPU=True)",
        "1.20",
        None,
        "Legacy PyCUDA GPU paths are not carried into GPy2.",
    ),
    Deprecation(
        "var-dtc-parallel",
        "GPy.inference.latent_function_inference.VarDTC_minibatch",
        "1.20",
        None,
        "MPI/minibatch VarDTC parallelisation is not carried into GPy2.",
    ),
    Deprecation(
        "gpu-init",
        "GPy.util.gpu_init",
        "1.20",
        None,
        "Legacy PyCUDA/scikits.cuda initialisation is not carried into GPy2.",
    ),
    Deprecation(
        "linalg-gpu",
        "GPy.util.linalg_gpu",
        "1.20",
        None,
        "Legacy PyCUDA linear-algebra helpers are not carried into GPy2.",
    ),
    Deprecation(
        "psicomp-rbf-gpu",
        "GPy.kern.src.psi_comp.rbf_psi_gpucomp.PSICOMP_RBF_GPU",
        "1.20",
        None,
        "Legacy PyCUDA RBF psi-statistics are not carried into GPy2.",
    ),
    Deprecation(
        "psicomp-ssrbf-gpu",
        "GPy.kern.src.psi_comp.ssrbf_psi_gpucomp.PSICOMP_SSRBF_GPU",
        "1.20",
        None,
        "Legacy PyCUDA spike-and-slab RBF psi-statistics are not carried into GPy2.",
    ),
)

REGISTRY: dict[str, Deprecation] = {entry.key: entry for entry in _ENTRIES}


def _is_gpy_internal_module(module_name: str) -> bool:
    return module_name == "GPy" or (module_name.startswith("GPy.") and not module_name.startswith("GPy.testing"))


def warn_deprecated(key: str, stacklevel: int = 2) -> None:
    """Emit the registered ``FutureWarning`` for ``key``.

    ``stacklevel`` follows ``warnings.warn``: the default of 2 attributes the
    warning to the caller of the function that called this helper.
    """
    warnings.warn(REGISTRY[key].message(), FutureWarning, stacklevel=stacklevel + 1)


def warn_deprecated_if_external(key: str, stacklevel: int = 2) -> None:
    """Emit ``FutureWarning`` for ``key`` only when called outside GPy internals."""
    try:
        frame = sys._getframe(stacklevel)
    except ValueError:
        return
    if _is_gpy_internal_module(frame.f_globals.get("__name__", "")):
        return
    warn_deprecated(key, stacklevel=stacklevel + 1)


def render_table() -> str:
    """Markdown table of the registry, as checked in to ``DEPRECATIONS.md``."""
    rows = [
        "| Feature | Visible since | Replacement | GPy2 status |",
        "|---|---|---|---|",
    ]
    for key in sorted(REGISTRY):
        entry = REGISTRY[key]
        rows.append(f"| `{entry.feature}` | {entry.since} | {entry.replacement or '-'} | {entry.gpy2_status} |")
    return "\n".join(rows)
