"""Gradients of the psi statistics follow ``dL_dpsi``, and one evaluation computes them once."""

from unittest.mock import patch

import numpy as np
import pytest

import GPy
from GPy.core.parameterization.variational import NormalPosterior
from GPy.kern.src.psi_comp import PSICOMP_RBF_GPU
from GPy.kern.src.psi_comp.ssrbf_psi_gpucomp import PSICOMP_SSRBF_GPU

KERNELS = {
    "RBF": lambda: GPy.kern.RBF(2, ARD=True),
    "Linear": lambda: GPy.kern.Linear(2, ARD=True),
    "Matern32": lambda: GPy.kern.Matern32(2),
    "RBF+Bias": lambda: GPy.kern.RBF(2) + GPy.kern.Bias(2),
}


def _model(kernel, noise):
    rng = np.random.default_rng(0)
    Y, X = rng.normal(size=(12, 3)), rng.normal(size=(12, 2))
    return GPy.models.BayesianGPLVM(
        Y,
        2,
        X=X,
        X_variance=np.full((12, 2), 0.2),
        Z=X[:4].copy(),
        num_inducing=4,
        kernel=KERNELS[kernel](),
        likelihood=GPy.likelihoods.Gaussian(variance=noise),
    )


@pytest.mark.parametrize("kernel", KERNELS)
def test_gradient_after_a_change_to_the_noise_alone(kernel):
    m = _model(kernel, 1.0)
    m.likelihood.variance = 0.2
    np.testing.assert_allclose(m.gradient, _model(kernel, 0.2).gradient, rtol=1e-9)


@pytest.mark.parametrize("kernel", ["RBF", "Linear", "Matern32"])
def test_gradients_follow_dL_dpsi_changed_in_place(kernel):
    rng = np.random.default_rng(0)
    k = KERNELS[kernel]()
    qX = NormalPosterior(rng.normal(size=(6, 2)), np.full((6, 2), 0.3))
    Z = rng.normal(size=(4, 2))
    dL = [rng.normal(size=6), rng.normal(size=(6, 4)), np.eye(4)]
    before = np.array(k.gradients_Z_expectations(*dL, Z, qX))
    for d in dL:
        d *= 2.0
    np.testing.assert_allclose(k.gradients_Z_expectations(*dL, Z, qX), 2.0 * before, rtol=1e-12)


@pytest.mark.parametrize("kernel", ["RBF", "Linear", "Matern32"])
def test_one_evaluation_computes_the_derivatives_once(kernel):
    m = _model(kernel, 0.5)
    psicomp = m.kern.psicomp
    with patch.object(psicomp, "_psiDer_compute", wraps=psicomp._psiDer_compute) as compute:
        m.kern.parameters[0][:] = 1.5
        assert compute.call_count == 1
        compute.reset_mock()
        m.likelihood.variance = 0.7
        assert compute.call_count == 1


@pytest.mark.parametrize("cls", [PSICOMP_RBF_GPU, PSICOMP_SSRBF_GPU])
def test_gpu_classes_follow_dL_dpsi(cls):
    """Without a GPU, with the computation replaced."""
    psicomp = cls.__new__(cls)
    psicomp._psiDer_compute_gpu = lambda kern, d0, d1, d2, Z, qX: d0.sum()
    k, Z, qX = GPy.kern.RBF(1), np.zeros((2, 1)), NormalPosterior(np.zeros((3, 1)), np.ones((3, 1)))
    d0, d1, d2 = np.ones(3), np.ones((3, 2)), np.eye(2)
    assert psicomp.psiDerivativecomputations(k, d0, d1, d2, Z, qX) == 3.0
    d0 *= 2.0
    assert psicomp.psiDerivativecomputations(k, d0, d1, d2, Z, qX) == 6.0
