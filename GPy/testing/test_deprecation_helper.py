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


def _param_class():
    import GPy

    GPy.Param("x", np.ones(2))


def _parameterized_class():
    import GPy

    GPy.Parameterized("p")


def _obsar_class():
    import GPy

    GPy.ObsAr(np.ones(2))


def _pickleable_pickle():
    import io
    import GPy

    X = np.linspace(0, 1, 5)[:, None]
    Y = np.sin(X)
    m = GPy.models.GPRegression(X, Y)
    m.pickle(io.BytesIO())


def _state_space_use_cython():
    import GPy

    X = np.linspace(0, 4, 12)[:, None]
    Y = np.sin(X)
    GPy.models.StateSpace(X, Y, GPy.kern.sde_Matern32(1), use_cython=True)


def _lfm1_kernel():
    from GPy.kern.src.lfm1 import LFM1

    LFM1()


def _paramz_module():
    import importlib

    # Attribute access on the vendored module from outside GPy (this test module).
    return importlib.import_module("paramz").Param


def _paramz_load():
    import io
    import pickle
    from GPy.core.parameterization import paramz_load

    buf = io.BytesIO(pickle.dumps({"ok": True}))
    assert paramz_load(buf) == {"ok": True}


def _parameterized_save_hdf5():
    import sys
    import types
    import GPy

    class _FakeFile:
        def __init__(self, filename, mode):
            pass

        def create_dataset(self, name, shape, dtype):
            return np.empty(shape, dtype=dtype)

        def close(self):
            pass

    fake_h5py = types.ModuleType("h5py")
    fake_h5py.File = _FakeFile
    prev = sys.modules.get("h5py")
    sys.modules["h5py"] = fake_h5py
    try:
        X = np.linspace(0, 1, 5)[:, None]
        Y = np.sin(X)
        m = GPy.models.GPRegression(X, Y)
        m.save("ignored.h5", ftype="HDF5")
    finally:
        if prev is None:
            sys.modules.pop("h5py", None)
        else:
            sys.modules["h5py"] = prev


def _mpi_comm():
    from GPy.inference.latent_function_inference.var_dtc_parallel import VarDTC_minibatch

    VarDTC_minibatch(mpi_comm=object())


def _use_gpu():
    import GPy

    with contextlib.suppress(ImportError):
        GPy.kern.RBF(1, useGPU=True)


def _var_dtc_parallel():
    from GPy.inference.latent_function_inference.var_dtc_parallel import VarDTC_minibatch

    VarDTC_minibatch()


def _gpu_init():
    mod = importlib.import_module("GPy.util.gpu_init")
    importlib.reload(mod)


def _linalg_gpu():
    mod = importlib.import_module("GPy.util.linalg_gpu")
    importlib.reload(mod)


def _psicomp_rbf_gpu():
    from GPy.kern.src.psi_comp.rbf_psi_gpucomp import PSICOMP_RBF_GPU

    with contextlib.suppress(ImportError):
        PSICOMP_RBF_GPU()


def _psicomp_ssrbf_gpu():
    from GPy.kern.src.psi_comp.ssrbf_psi_gpucomp import PSICOMP_SSRBF_GPU

    with contextlib.suppress(ImportError):
        PSICOMP_SSRBF_GPU()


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
    "param-class": _param_class,
    "parameterized-class": _parameterized_class,
    "obsar-class": _obsar_class,
    "pickleable-pickle": _pickleable_pickle,
    "paramz-load": _paramz_load,
    "paramz-module": _paramz_module,
    "lfm1-kernel": _lfm1_kernel,
    "state-space-use-cython": _state_space_use_cython,
    "parameterized-save-hdf5": _parameterized_save_hdf5,
    "mpi-comm": _mpi_comm,
    "use-gpu": _use_gpu,
    "var-dtc-parallel": _var_dtc_parallel,
    "gpu-init": _gpu_init,
    "linalg-gpu": _linalg_gpu,
    "psicomp-rbf-gpu": _psicomp_rbf_gpu,
    "psicomp-ssrbf-gpu": _psicomp_ssrbf_gpu,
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


def test_no_transformation_is_registered_as_deprecated():
    """Transformations are core GPy API, not deprecated (CIP-0017, 2026-11-30)."""
    transform_names = {
        "Transformation",
        "Logexp",
        "Logistic",
        "Exponent",
        "NegativeExponent",
        "NegativeLogexp",
        "Square",
    }
    for entry in deprecation.REGISTRY.values():
        for name in transform_names:
            assert name not in entry.feature, (entry.key, entry.feature)


def test_gpy_internal_use_emits_no_paramz_deprecation_warnings():
    """Constructing and optimising standard GPy models must not emit Phase 5a warnings."""
    import io
    import pickle
    import GPy

    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 2))
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(10, 1))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        m = GPy.models.GPRegression(X, Y)
        m.optimize(max_iters=3)
        sm = GPy.models.SparseGPRegression(X, Y, num_inducing=4)
        sm.optimize(max_iters=3)
        raw = pickle.dumps(m)
        loaded = GPy.load(io.BytesIO(raw))
        assert loaded.X.shape == X.shape
    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert not future_warnings, [str(w.message) for w in future_warnings]


def test_user_parameterized_subclass_warns():
    """Subclassing GPy.Parameterized outside GPy internals emits FutureWarning."""
    import GPy

    class UserModel(GPy.Parameterized):
        pass

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        UserModel("user")
    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future_warnings) == 1
    assert deprecation.REGISTRY["parameterized-class"].message() in str(future_warnings[0].message)


def test_sparse_gp_mpi_warns_on_mpi_comm():
    """Passing mpi_comm to SparseGP_MPI emits the mpi-comm FutureWarning."""
    from GPy.core.sparse_gp_mpi import SparseGP_MPI

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        with pytest.raises(AssertionError, match="inference_method has to support MPI"):
            SparseGP_MPI(None, None, None, None, None, inference_method=object(), mpi_comm=object())
    messages = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
    assert deprecation.REGISTRY["mpi-comm"].message() in messages


def test_ss_mrd_warns_on_mpi_comm():
    """Passing mpi_comm to SSMRD emits the mpi-comm FutureWarning."""
    from GPy.models.ss_mrd import SSMRD

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        with contextlib.suppress(Exception):
            SSMRD([], 1, mpi_comm=object())
    messages = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
    assert deprecation.REGISTRY["mpi-comm"].message() in messages
