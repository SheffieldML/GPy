# Copyright (c) 2012, 2013 GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
import numpy as np
import pytest
from scipy.special import erf
from ..kern.src.eq_ode1 import lnDifErf

verbose = 0


class TestLnDifErf:
    """Test suite for lnDifErf function - numerical stability and correctness."""

    def setup_method(self):
        """Set up test data."""
        # Test cases covering different scenarios
        self.test_cases = [
            # Case 1: Arguments of different signs
            (np.array([1.0, 2.0, -1.0]), np.array([1.0, 1.0, 1.0])),  # z1 positive/negative, z2 positive
            (np.array([-1.0, -2.0, 1.0]), np.array([1.0, 1.0, 1.0])),  # z1 negative/positive, z2 positive
            # Case 2: z1 = z2 (should return -inf)
            (np.array([1.0, 2.0, 0.5]), np.array([1.0, 2.0, 0.5])),
            # Case 3: Both arguments non-negative
            (np.array([0.5, 1.0, 2.0]), np.array([1.0, 1.5, 2.5])),
            (np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.0, 1.5])),
            # Case 4: Both arguments non-positive
            (np.array([-0.5, -1.0, -2.0]), np.array([-1.0, -1.5, -2.5])),
            (np.array([-1.0, -2.0, -3.0]), np.array([-0.5, -1.0, -1.5])),
            # Edge cases
            (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])),  # Both zero
            (np.array([1e-10, 1e-8, 1e-6]), np.array([1e-9, 1e-7, 1e-5])),  # Very small positive
            (np.array([-1e-10, -1e-8, -1e-6]), np.array([-1e-9, -1e-7, -1e-5])),  # Very small negative
            (np.array([10.0, 20.0, 30.0]), np.array([15.0, 25.0, 35.0])),  # Large positive
            (np.array([-10.0, -20.0, -30.0]), np.array([-15.0, -25.0, -35.0])),  # Large negative
        ]

    def test_lnDifErf_basic_functionality(self):
        """Test basic functionality of lnDifErf."""
        z1 = np.array([1.0, -1.0, 0.5])
        z2 = np.array([1.0, 1.0, 1.0])

        result = lnDifErf(z1, z2)

        # Check output shape
        assert result.shape == z1.shape

        # Check that result is finite (except for z1 == z2 case)
        assert np.all(np.isfinite(result[z1 != z2]))

        # Check that z1 == z2 returns -inf
        assert result[z1 == z2] == -np.inf

    def test_lnDifErf_different_signs(self):
        """Test lnDifErf when arguments have different signs."""
        # Case 1: z1 positive, z2 positive
        z1 = np.array([1.0, 2.0, 3.0])
        z2 = np.array([0.5, 1.0, 1.5])

        result = lnDifErf(z1, z2)

        # Should be finite and reasonable
        assert np.all(np.isfinite(result))
        assert np.all(result < 0)  # log of difference should be negative

        # Case 1: z1 negative, z2 positive
        z1 = np.array([-1.0, -2.0, -3.0])
        z2 = np.array([0.5, 1.0, 1.5])

        result = lnDifErf(z1, z2)

        # Should be finite and reasonable
        assert np.all(np.isfinite(result))

    def test_lnDifErf_equal_arguments(self):
        """Test lnDifErf when z1 == z2."""
        z1 = np.array([1.0, 2.0, 0.5, -1.0])
        z2 = np.array([1.0, 2.0, 0.5, -1.0])

        result = lnDifErf(z1, z2)

        # All results should be -inf
        assert np.all(result == -np.inf)

        # Test with values that are actually different (not at floating-point precision limit)
        z1 = np.array([1.0, 2.0, 0.5, -1.0])
        z2 = np.array([1.0 + 1e-10, 2.0 + 1e-10, 0.5 + 1e-10, -1.0 + 1e-10])

        result = lnDifErf(z1, z2)

        # These should be finite values, not -inf, since they're actually different
        assert np.all(np.isfinite(result))

    def test_lnDifErf_both_positive(self):
        """Test lnDifErf when both arguments are positive (both z1 < z2 and z1 > z2)."""
        z1 = np.array([0.3, 0.5, 1.0, 2.0, 1.2])
        z2 = np.array([1.2, 1.0, 1.5, 2.5, 0.3])

        result = lnDifErf(z1, z2)
        expected = np.log(np.abs(erf(z1) - erf(z2)))

        assert np.all(np.isfinite(result))
        np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-13)

    def test_lnDifErf_both_negative(self):
        """Test lnDifErf when both arguments are negative (both z1 < z2 and z1 > z2)."""
        z1 = np.array([-0.5, -1.0, -2.0, -1.2])
        z2 = np.array([-1.0, -1.5, -2.5, -0.3])

        result = lnDifErf(z1, z2)
        expected = np.log(np.abs(erf(z1) - erf(z2)))

        assert np.all(np.isfinite(result))
        np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-13)

    def test_lnDifErf_edge_cases(self):
        """Test lnDifErf with edge cases."""
        # Very small values
        z1 = np.array([1e-10, 1e-8, 1e-6])
        z2 = np.array([1e-9, 1e-7, 1e-5])

        result = lnDifErf(z1, z2)
        assert np.all(np.isfinite(result))

        # Very large values
        z1 = np.array([10.0, 20.0, 30.0])
        z2 = np.array([15.0, 25.0, 35.0])

        result = lnDifErf(z1, z2)
        assert np.all(np.isfinite(result))

        # Zero values
        z1 = np.array([0.0, 0.0, 0.0])
        z2 = np.array([0.0, 0.0, 0.0])

        result = lnDifErf(z1, z2)
        assert np.all(result == -np.inf)

    def test_lnDifErf_numerical_stability(self):
        """Test numerical stability of lnDifErf."""
        # Test with values that could cause numerical issues
        z1 = np.array([1e-15, 1e-10, 1e-5, 1.0, 10.0, 100.0])
        z2 = np.array([1e-14, 1e-9, 1e-4, 1.1, 11.0, 101.0])

        result = lnDifErf(z1, z2)

        # All results should be finite
        assert np.all(np.isfinite(result))

        # No NaN values
        assert not np.any(np.isnan(result))

        # No infinite values (except for z1 == z2)
        finite_mask = z1 != z2
        assert np.all(np.isfinite(result[finite_mask]))

    def test_lnDifErf_consistency_with_matlab(self):
        """Test consistency with MATLAB implementation logic."""
        # Test cases that should match MATLAB's lnDiffErfs behavior

        # Case 1: Different signs (MATLAB Case 1)
        z1 = np.array([1.0, -1.0, 0.5])
        z2 = np.array([1.0, 1.0, 1.0])

        result = lnDifErf(z1, z2)

        # For different signs, MATLAB uses log(abs(erf(z1) - erf(z2)))
        # For z1=1.0, z2=1.0: should be -inf
        # For z1=-1.0, z2=1.0: should be log(abs(erf(-1) - erf(1)))
        # For z1=0.5, z2=1.0: should use erfcx formula

        assert result[0] == -np.inf  # z1 == z2
        assert np.isfinite(result[1])  # different signs
        assert np.isfinite(result[2])  # both positive

    def test_lnDifErf_vectorization(self):
        """Test that lnDifErf works with different array shapes."""
        # Scalar inputs
        result = lnDifErf(1.0, 2.0)
        assert np.isscalar(result)
        assert np.isfinite(result)

        # 1D arrays
        z1 = np.array([1.0, 2.0, 3.0])
        z2 = np.array([0.5, 1.0, 1.5])
        result = lnDifErf(z1, z2)
        assert result.shape == z1.shape

        # 2D arrays
        z1 = np.array([[1.0, 2.0], [3.0, 4.0]])
        z2 = np.array([[0.5, 1.0], [1.5, 2.0]])
        result = lnDifErf(z1, z2)
        assert result.shape == z1.shape

    def test_lnDifErf_symmetry_properties(self):
        """Test symmetry properties of lnDifErf: log|erf(z1) - erf(z2)| is symmetric and even."""
        z1 = np.array([1.0, 2.0, 3.0, 0.3, -1.2, -0.5, 0.0, 100.0])
        z2 = np.array([0.5, 1.0, 1.5, 1.2, -0.3, 1.0, 0.7, 101.0])

        result1 = lnDifErf(z1, z2)
        result2 = lnDifErf(z2, z1)
        result_neg = lnDifErf(-z1, -z2)

        assert np.all(np.isfinite(result1))
        np.testing.assert_allclose(result1, result2, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(result1, result_neg, rtol=1e-14, atol=1e-14)

    def test_lnDifErf_extreme_values(self):
        """Test lnDifErf with extreme values."""
        # Very large positive values
        z1 = np.array([1000.0, 2000.0])
        z2 = np.array([1001.0, 2001.0])

        result = lnDifErf(z1, z2)
        assert np.all(np.isfinite(result))

        # Very large negative values
        z1 = np.array([-1000.0, -2000.0])
        z2 = np.array([-1001.0, -2001.0])

        result = lnDifErf(z1, z2)
        assert np.all(np.isfinite(result))

        # Mixed extreme values
        z1 = np.array([1000.0, -1000.0])
        z2 = np.array([1001.0, 1001.0])

        result = lnDifErf(z1, z2)
        assert np.all(np.isfinite(result))

    def test_lnDifErf_random_inputs(self):
        """Test lnDifErf with random inputs to catch edge cases."""
        np.random.seed(42)  # For reproducible tests

        for _ in range(100):
            # Generate random inputs
            z1 = np.random.randn(10) * 10  # Random values in [-30, 30]
            z2 = np.random.randn(10) * 10

            # Avoid z1 == z2 exactly
            z2 = z2 + np.random.randn(10) * 1e-10

            result = lnDifErf(z1, z2)

            # Basic checks
            assert result.shape == z1.shape
            assert not np.any(np.isnan(result))

            # Check that equal inputs give -inf
            equal_mask = np.abs(z1 - z2) < 1e-15
            if np.any(equal_mask):
                assert np.all(result[equal_mask] == -np.inf)

            # Check that other results are finite
            finite_mask = ~equal_mask
            if np.any(finite_mask):
                assert np.all(np.isfinite(result[finite_mask]))


def test_lnDifErf_manual_verification():
    """Manual verification of lnDifErf with known values (scalar and array)."""
    # Test case 1: 0 < z1 < z2 (regression for sign-clamping bug)
    for z1_s, z2_s in [(0.3, 1.2), (1.2, 0.3), (-0.3, -1.2), (-1.2, -0.3), (0.5, 1.0), (-0.5, 1.0), (0.0, 0.8)]:
        expected = np.log(np.abs(erf(z1_s) - erf(z2_s)))
        np.testing.assert_allclose(lnDifErf(z1_s, z2_s), expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(lnDifErf(np.array([z1_s]), np.array([z2_s]))[0], expected, rtol=1e-13, atol=1e-13)

    # Test case 2: z1 = z2 = 1.0 (equal)
    assert lnDifErf(1.0, 1.0) == -np.inf
    assert lnDifErf(np.array([1.0]), np.array([1.0]))[0] == -np.inf


def test_eq_ode1_kfu_kdiag_and_gradients_against_quadrature():
    """Regression test: EQ_ODE1 K_fu, Kdiag, and gradients match quadrature when 0 < z1 < z2."""
    from scipy.integrate import dblquad, quad
    from ..kern.src.eq_ode1 import EQ_ODE1

    S, lengthscale, decay = 1.1, 1.4, 1.3
    k = EQ_ODE1(
        input_dim=2,
        output_dim=1,
        rank=1,
        W=np.array([[S]]),
        lengthscale=np.array([lengthscale]),
        decay=np.array([decay]),
    )

    # z = 3.1 < t = 4.0 has z1 = (z - t)/l + B*l/2 = 0.267 > 0 and z2 = z/l + B*l/2 = 3.124 > z1
    t_vals = [0.5, 2.0, 4.0]
    z_vals = [0.2, 3.1, 4.8]
    X_out = np.array([[t, 0.0] for t in t_vals])
    X_lat = np.array([[z, 1.0] for z in z_vals])

    K_fu = k.K(X_out, X_lat)
    for i, t in enumerate(t_vals):
        for j, z in enumerate(z_vals):
            expected, _ = quad(
                lambda tau, t=t, z=z: S * np.exp(-decay * (t - tau)) * np.exp(-(((tau - z) / lengthscale) ** 2)),
                0.0,
                t,
            )
            np.testing.assert_allclose(K_fu[i, j], expected, rtol=1e-12, atol=1e-12)

    K_diag = k.Kdiag(X_out)
    for i, t in enumerate(t_vals):
        expected, _ = dblquad(
            lambda tau2, tau1, t=t: (
                S**2
                * np.exp(-decay * (t - tau1))
                * np.exp(-decay * (t - tau2))
                * np.exp(-(((tau1 - tau2) / lengthscale) ** 2))
            ),
            0.0,
            t,
            0.0,
            t,
        )
        np.testing.assert_allclose(K_diag[i], expected, rtol=1e-10, atol=1e-10)

    # Finite-difference checks for K_fu, Kdiag, and K_uf gradients
    rng = np.random.default_rng(7)
    dL_dKfu = rng.standard_normal(K_fu.shape)
    dL_dKdiag = rng.standard_normal(K_diag.shape)
    eps = 1e-6

    k.update_gradients_full(dL_dKfu, X_out, X_lat)
    for param in (k.lengthscale, k.decay, k.W):
        analytic = param.gradient.copy()
        vals = param.values.copy()
        numeric = np.zeros_like(analytic)
        for idx in np.ndindex(vals.shape):
            v = vals.copy()
            v[idx] += eps
            param[:] = v
            fp = np.sum(dL_dKfu * k.K(X_out, X_lat))
            v = vals.copy()
            v[idx] -= eps
            param[:] = v
            fm = np.sum(dL_dKfu * k.K(X_out, X_lat))
            param[:] = vals
            numeric[idx] = (fp - fm) / (2 * eps)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-7)

    k.update_gradients_diag(dL_dKdiag, X_out)
    for param in (k.lengthscale, k.decay, k.W):
        analytic = param.gradient.copy()
        vals = param.values.copy()
        numeric = np.zeros_like(analytic)
        for idx in np.ndindex(vals.shape):
            v = vals.copy()
            v[idx] += eps
            param[:] = v
            fp = np.sum(dL_dKdiag * k.Kdiag(X_out))
            v = vals.copy()
            v[idx] -= eps
            param[:] = v
            fm = np.sum(dL_dKdiag * k.Kdiag(X_out))
            param[:] = vals
            numeric[idx] = (fp - fm) / (2 * eps)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-7)

    dL_dKuf = dL_dKfu.T
    gZ = k.gradients_X(dL_dKuf, X_lat, X_out)[:, 0]
    num_gZ = np.zeros_like(gZ)
    for j in range(X_lat.shape[0]):
        Xp = X_lat.copy()
        Xp[j, 0] += eps
        Xm = X_lat.copy()
        Xm[j, 0] -= eps
        num_gZ[j] = (np.sum(dL_dKuf * k.K(Xp, X_out)) - np.sum(dL_dKuf * k.K(Xm, X_out))) / (2 * eps)
    np.testing.assert_allclose(gZ, num_gZ, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
