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
)

REGISTRY: dict[str, Deprecation] = {entry.key: entry for entry in _ENTRIES}


def warn_deprecated(key: str, stacklevel: int = 2) -> None:
    """Emit the registered ``FutureWarning`` for ``key``.

    ``stacklevel`` follows ``warnings.warn``: the default of 2 attributes the
    warning to the caller of the function that called this helper.
    """
    warnings.warn(REGISTRY[key].message(), FutureWarning, stacklevel=stacklevel + 1)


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
