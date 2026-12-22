"""Checks recorded by the CIP-001F deprecation audit (1.16.1 against main).

The audit diffed the public API of v1.16.1 against main (``scripts/api_inventory.py`` run on
both trees, plus an AST diff of every public top-level name). Nothing public was removed. These
tests pin the parts of that result that code could silently regress.
"""

import warnings

import numpy as np
import GPy


def _model():
    X = np.linspace(0, 1, 8)[:, None]
    return GPy.models.GPRegression(X, np.sin(3 * X))


def test_state_space_use_cython_default_does_not_warn():
    X = np.linspace(0, 4, 12)[:, None]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GPy.models.StateSpace(X, np.sin(X), GPy.kern.sde_Matern32(1))
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]


def test_state_space_use_cython_true_warns_once_and_still_fits():
    X = np.linspace(0, 4, 12)[:, None]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = GPy.models.StateSpace(X, np.sin(X), GPy.kern.sde_Matern32(1), use_cython=True)
    messages = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
    assert len(messages) == 1 and "use_cython=True" in messages[0]
    assert np.isfinite(m.log_likelihood())


def test_legacy_constraint_and_prior_keywords_still_accepted():
    """1.16 signatures spelled out ``warning`` and ``trigger_parent``; main hides them behind ``*args, **kwargs``."""
    m = _model()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.kern.variance.constrain_positive(warning=False, trigger_parent=True)
        m.kern.lengthscale.constrain_bounded(0.1, 5.0, warning=False, trigger_parent=True)
        m.likelihood.variance.fix(warning=False)
        m.likelihood.variance.unfix()
        m.kern.variance.set_prior(GPy.priors.Gamma(1.0, 1.0), warning=False)
        m.kern.variance.unset_priors()
        m.kern.variance.unconstrain()
        m.constrain_fixed(0.5, warning=False)
    assert not [w for w in caught if issubclass(w.category, (FutureWarning, DeprecationWarning))]


def test_ep_finite_default_iterations_is_recorded():
    """EP defaults to 200 sweeps on main (1.16.1: unbounded). The change is a release-note item."""
    from GPy.inference.latent_function_inference import EP, EPDTC

    assert EP().max_iters == 200
    assert EPDTC().max_iters == 200


def test_no_package_module_imports_a_compiled_helper():
    """The compiled helpers were removed (CIP-000E Phase 2); nothing in GPy may import them."""
    import ast
    import pathlib

    root = pathlib.Path(GPy.__file__).parent
    offenders = []
    for path in root.rglob("*.py"):
        if "testing" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            if any(n.split(".")[-1].endswith("_cython") for n in names):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not offenders, offenders
