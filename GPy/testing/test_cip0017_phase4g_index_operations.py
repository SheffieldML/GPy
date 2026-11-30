"""CIP-0017 Phase 4g: GP, HeteroscedasticGaussian, and SSGPLVM off _parent_index_/_raveled_index."""

import pathlib

import numpy as np

import GPy
from GPy.core.parameterization.variational import NormalPosterior
from GPy.likelihoods import HeteroscedasticGaussian
from GPy.models.ss_gplvm import IBPPosterior, SLVMPosterior

GPY_ROOT = pathlib.Path(GPy.__file__).parent


def test_target_modules_do_not_reference_paramz_index_internals():
    for relative in ("core/gp.py", "likelihoods/gaussian.py", "models/ss_gplvm.py"):
        source = (GPY_ROOT / relative).read_text(encoding="utf-8")
        assert "_parent_index_" not in source, relative
        assert "_raveled_index" not in source, relative


def test_heteroscedastic_gaussian_resize_preserves_parameter_slot():
    lik = HeteroscedasticGaussian(Y_metadata={"output_index": np.arange(5)[:, None]})
    idx_before = lik.parameters.index(lik.variance)
    lik.resize_for_data(8)
    assert lik.variance.shape == (8, 1)
    assert lik.parameters.index(lik.variance) == idx_before


def test_gplvm_and_bgplvm_set_XY_preserve_X_parameter_slot():
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(10, 3))

    m = GPy.models.GPLVM(Y, input_dim=2)
    idx_before = m.parameters.index(m.X)
    m.set_XY(X=rng.normal(size=(10, 2)), Y=Y)
    assert m.parameters.index(m.X) == idx_before

    bm = GPy.models.BayesianGPLVM(Y, input_dim=2, num_inducing=4)
    idx_before_b = bm.parameters.index(bm.X)
    new_q = NormalPosterior(rng.normal(size=(10, 2)), np.ones((10, 2)) * 0.5)
    bm.set_XY(X=new_q, Y=Y)
    assert bm.parameters.index(bm.X) == idx_before_b


def test_ssgplvm_posteriors_getitem_places_sliced_params_in_original_slots():
    means = np.arange(12.0).reshape(4, 3)
    variances = np.ones((4, 3)) * 0.5
    bprob = np.full((4, 3), 0.4)

    for cls in (IBPPosterior, SLVMPosterior):
        post = cls(means.copy(), variances.copy(), bprob.copy())
        sliced = post[:2]
        assert sliced.mean.shape == (2, 3)
        assert sliced.variance.shape == (2, 3)
        assert sliced.binary_prob.shape == (2, 3)
        assert sliced.parameters[post.parameters.index(post.mean)] is sliced.mean
        assert sliced.parameters[post.parameters.index(post.variance)] is sliced.variance
        assert sliced.parameters[post.parameters.index(post.binary_prob)] is sliced.binary_prob
        assert sliced.parameters[post.parameters.index(post.tau)] is sliced.tau
