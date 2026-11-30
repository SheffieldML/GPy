# Copyright (c) 2026, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
"""
Regression tests for Laplace approximations with negative curvature (non-log-concave likelihoods).

When W = -d2 log p / df2 has negative entries, the Laplace mode must stay a stationary point of the
unclipped objective, so that implicit gradients are correct. The Woodbury inverse may then be
indefinite, which must not be silently treated as positive definite.
"""

import unittest
import warnings

import numpy as np

import GPy
from GPy.inference.latent_function_inference import Laplace
from GPy.kern import RBF


def _studentt_outlier_model(seed=7):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(-3, 3, size=(20, 1)), axis=0)
    y = 2.0 * np.sin(X[:, 0:1]) + 0.2 * rng.standard_normal((20, 1))
    y[5, 0] += 8.0
    lik = GPy.likelihoods.StudentT(deg_free=3.0, sigma2=0.1)
    m = GPy.core.GP(X, y, RBF(1, variance=2.0, lengthscale=1.0), lik, inference_method=Laplace())
    m.inference_method._mode_finding_tolerance = 1e-12
    m.inference_method._mode_finding_max_iter = 200
    return m, X, y, lik


class TestBStatisticsNegativeW(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        X = np.sort(rng.uniform(-2, 2, size=(8, 1)), axis=0)
        self.K = RBF(1, variance=1.0, lengthscale=1.0).K(X)
        self.inference = Laplace()

    def test_lu_path_matches_dense_formulas(self):
        # Negative entries that keep K^{-1} + diag(W) positive definite.
        W = np.array([0.4, 0.2, -0.05, 0.3, 0.1, -0.02, 0.5, 0.25]).reshape(-1, 1)
        Kinv = np.linalg.inv(self.K)
        self.assertGreater(np.linalg.eigvalsh(Kinv + np.diag(W.ravel())).min(), 0)

        K_Wi_i, logdet_I_KW, I_KW_i, Ki_W_i = self.inference._compute_B_statistics(self.K, W, False)

        I = np.eye(self.K.shape[0])
        dense_K_Wi_i = np.linalg.inv(self.K + np.diag(1.0 / W.ravel()))
        dense_Ki_W_i = np.linalg.inv(Kinv + np.diag(W.ravel()))
        self.assertTrue(np.allclose(K_Wi_i, dense_K_Wi_i, atol=1e-8))
        self.assertTrue(np.allclose(Ki_W_i, dense_Ki_W_i, atol=1e-8))
        self.assertTrue(np.allclose(I_KW_i, -np.dot(self.K, dense_K_Wi_i) + I, atol=1e-8))
        self.assertAlmostEqual(logdet_I_KW, np.linalg.slogdet(I + self.K * W.ravel()[None, :])[1], places=8)

    def test_positive_definite_path_unchanged_for_log_concave_w(self):
        # All W >= 0 takes the Cholesky path; it must agree with the dense formulas.
        W = np.array([0.4, 0.2, 0.0, 0.3, 0.1, 0.05, 0.5, 0.25]).reshape(-1, 1)
        K_Wi_i, logdet_I_KW, _, Ki_W_i = self.inference._compute_B_statistics(self.K, W, True)
        dense_Ki_W_i = np.linalg.inv(np.linalg.inv(self.K) + np.diag(W.ravel()))
        self.assertTrue(np.allclose(Ki_W_i, dense_Ki_W_i, atol=1e-8))
        self.assertTrue(np.isfinite(logdet_I_KW))
        self.assertTrue(np.all(np.isfinite(K_Wi_i)))

    def test_indefinite_posterior_precision_gives_infinite_logdet(self):
        W = np.zeros((8, 1))
        W[0, 0] = -50.0  # K^{-1} + diag(W) is not positive definite
        K_Wi_i, logdet_I_KW, I_KW_i, Ki_W_i = self.inference._compute_B_statistics(self.K, W, False)
        self.assertEqual(logdet_I_KW, np.inf)
        for arr in (K_Wi_i, I_KW_i, Ki_W_i):
            self.assertTrue(np.all(np.isfinite(arr)))


class TestLaplaceNegativeCurvatureModel(unittest.TestCase):
    def test_checkgrad_passes_with_outlier(self):
        m, _, _, _ = _studentt_outlier_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.parameters_changed()
        self.assertTrue(m.checkgrad(), "Laplace gradients disagree with finite differences")

    def test_mode_is_stationary_for_unclipped_likelihood(self):
        m, X, y, lik = _studentt_outlier_model()
        m.parameters_changed()
        K = m.kern.K(X)
        Ki_f = m.posterior.woodbury_vector
        f = K.dot(Ki_f)
        # At the mode, grad log p(y|f) = K^{-1} f, i.e. dlogpdf_df(f) - Ki_f = 0.
        residual = np.max(np.abs(lik.dlogpdf_df(f, y) - Ki_f))
        self.assertLess(residual, 1e-5)

    def test_prediction_and_woodbury_chol_with_indefinite_woodbury_inv(self):
        m, X, _, _ = _studentt_outlier_model()
        m.parameters_changed()
        Wi = m.posterior.woodbury_inv
        self.assertLess(np.linalg.eigvalsh(0.5 * (Wi + Wi.T)).min(), 0)

        mu, var = m.predict(X[:5])
        self.assertTrue(np.all(np.isfinite(mu)))
        self.assertTrue(np.all(np.isfinite(var)))

        with self.assertRaises(np.linalg.LinAlgError) as ctx:
            _ = m.posterior.woodbury_chol
        self.assertIn("negative curvature", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
