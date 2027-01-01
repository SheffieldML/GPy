"""Deprecation helper, registry and DEPRECATIONS.md stay consistent (CIP-0010 / REQ-0003)."""

import contextlib
import importlib
import warnings

import numpy as np
import pytest

from GPy.testing._checkout import REPO, needs_checkout
from GPy.util import deprecation

DEPRECATIONS_MD = REPO / "DEPRECATIONS.md"


def _kern_plot():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import GPy

    GPy.plotting.change_plotting_library("matplotlib")
    GPy.kern.RBF(1).plot()


def _init_empirical():
    from GPy.util.initialization import initialize_latent

    initialize_latent("empirical_samples", 2, np.random.RandomState(0).randn(10, 3))


def _param_to_array():
    from GPy.util.misc import param_to_array

    param_to_array(np.zeros(3))


def _finish():
    from GPy.inference.optimization.verbose_optimization import VerboseOptimization

    VerboseOptimization.finish(None, None)


def _scg():
    from GPy.inference.optimization.optimization import opt_SCG

    opt_SCG(max_iters=1, max_f_eval=10)


def _gamma():
    from GPy.core.parameterization.priors import gamma_from_EV

    gamma_from_EV(1.0, 1.0)


def _wishard():
    from GPy.core.gp import GP

    class Fake:
        def predict_wishart_embedding(self, *args):
            return "ok"

    assert GP.predict_wishard_embedding(Fake(), None) == "ok"


def _visualize():
    mod = importlib.import_module("GPy.plotting.matplot_dep.visualize")
    importlib.reload(mod)


def _stick():
    with contextlib.suppress(ImportError):  # vidden is optional; the warning is emitted before the import
        importlib.import_module("GPy.examples.stick_explorer_spike")


TRIGGERS = {
    "kern-plot": _kern_plot,
    "init-empirical-samples": _init_empirical,
    "param-to-array": _param_to_array,
    "verbose-optimization-finish": _finish,
    "scg-max-f-eval": _scg,
    "gamma-from-ev": _gamma,
    "predict-wishard-embedding": _wishard,
    "visualize-module": _visualize,
    "stick-explorer-spike": _stick,
}


def test_every_registry_entry_has_a_trigger():
    assert set(TRIGGERS) == set(deprecation.REGISTRY)


@pytest.mark.parametrize("key", sorted(deprecation.REGISTRY))
def test_entry_point_warns_with_documented_message(key):
    entry = deprecation.REGISTRY[key]
    if key == "stick-explorer-spike":
        import sys

        sys.modules.pop("GPy.examples.stick_explorer_spike", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        TRIGGERS[key]()
    messages = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
    assert entry.message() in messages
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning) and "GPy" in str(w.message)]


def test_message_names_replacement_or_gpy2_status():
    replaced = deprecation.Deprecation("k", "A.b", "1.20", "A.c")
    assert replaced.message() == "A.b is deprecated since GPy 1.20; use A.c instead."
    gone = deprecation.Deprecation("k", "A.b", "1.20")
    assert "not carried into GPy2 (see CIP-0010)" in gone.message()
    assert gone.gpy2_status == "not carried"


def test_warn_deprecated_attributes_to_caller():
    def deprecated_function():
        deprecation.warn_deprecated("gamma-from-ev")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deprecated_function()
    assert caught[0].filename == __file__


def test_unknown_key_raises():
    with pytest.raises(KeyError):
        deprecation.warn_deprecated("no-such-entry")


@needs_checkout
def test_deprecations_md_matches_registry():
    text = DEPRECATIONS_MD.read_text()
    begin, end = "<!-- BEGIN DEPRECATIONS TABLE -->", "<!-- END DEPRECATIONS TABLE -->"
    table = text.split(begin)[1].split(end)[0].strip()
    assert table == deprecation.render_table()
