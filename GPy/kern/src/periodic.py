# Copyright (c) 2012, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)


import numpy as np
from .kern import Kern
from ...util.linalg import mdot
from ...util.decorators import silence_errors
from ...core.parameterization.param import Param
from GPy.core.parameterization.transformations import Logexp


class Periodic(Kern):
    def __init__(self, input_dim, variance, lengthscale, period, n_freq, lower, upper, active_dims, name):
        """
        :type input_dim: int
        :param variance: the variance of the Matern kernel
        :type variance: float
        :param lengthscale: the lengthscale of the Matern kernel
        :type lengthscale: np.ndarray of size (input_dim,)
        :param period: the period
        :type period: float
        :param n_freq: the number of frequencies considered for the periodic subspace
        :type n_freq: int
        :rtype: kernel object
        """

        assert input_dim == 1, "Periodic kernels are only defined for input_dim=1"
        super(Periodic, self).__init__(input_dim, active_dims, name)
        self.input_dim = input_dim
        self.lower, self.upper = lower, upper
        self.n_freq = n_freq
        self.n_basis = 2 * n_freq
        self.variance = Param("variance", np.float64(variance), Logexp())
        self.lengthscale = Param("lengthscale", np.float64(lengthscale), Logexp())
        self.period = Param("period", np.float64(period), Logexp())
        self.link_parameters(self.variance, self.lengthscale, self.period)

    def _save_to_input_dict(self):
        input_dict = super(Periodic, self)._save_to_input_dict()
        input_dict["variance"] = self.variance.values.tolist()
        input_dict["lengthscale"] = self.lengthscale.values.tolist()
        input_dict["period"] = self.period.values.tolist()
        input_dict["n_freq"] = int(self.n_freq)
        input_dict["lower"] = float(self.lower)
        input_dict["upper"] = float(self.upper)
        return input_dict

    @staticmethod
    def _build_from_input_dict(kernel_class, input_dict):
        input_dict.pop("useGPU", None)
        for key in ("variance", "lengthscale", "period"):
            if key in input_dict:
                input_dict[key] = float(np.asarray(input_dict[key]).squeeze())
        return kernel_class(**input_dict)

    def _cos(self, alpha, omega, phase):
        def f(x):
            return alpha * np.cos(omega * x + phase)

        return f

    @silence_errors
    def _cos_factorization(self, alpha, omega, phase):
        r1 = np.sum(alpha * np.cos(phase), axis=1)[:, None]
        r2 = np.sum(alpha * np.sin(phase), axis=1)[:, None]
        r = np.sqrt(r1**2 + r2**2)
        psi = np.where(r1 != 0, (np.arctan(r2 / r1) + (r1 < 0.0) * np.pi), np.arcsin(r2))
        return r, omega[:, 0:1], psi

    @silence_errors
    def _int_computation(self, r1, omega1, phi1, r2, omega2, phi2):
        Gint1 = 1.0 / (omega1 + omega2.T) * (
            np.sin((omega1 + omega2.T) * self.upper + phi1 + phi2.T)
            - np.sin((omega1 + omega2.T) * self.lower + phi1 + phi2.T)
        ) + 1.0 / (omega1 - omega2.T) * (
            np.sin((omega1 - omega2.T) * self.upper + phi1 - phi2.T)
            - np.sin((omega1 - omega2.T) * self.lower + phi1 - phi2.T)
        )
        Gint2 = 1.0 / (omega1 + omega2.T) * (
            np.sin((omega1 + omega2.T) * self.upper + phi1 + phi2.T)
            - np.sin((omega1 + omega2.T) * self.lower + phi1 + phi2.T)
        ) + np.cos(phi1 - phi2.T) * (self.upper - self.lower)
        Gint = np.dot(r1, r2.T) / 2 * np.where(np.isnan(Gint1), Gint2, Gint1)
        return Gint

    @silence_errors
    def _int_x_computation(self, r1, omega1, phi1, r2, omega2, phi2):
        """The integral over ``x`` of ``x r1 cos(omega1 x + phi1) r2 cos(omega2 x + phi2)``."""

        def end(x):
            total = (omega1 + omega2.T) * x + phi1 + phi2.T
            difference = (omega1 - omega2.T) * x + phi1 - phi2.T
            plus = 1.0 / (omega1 + omega2.T)
            minus = 1.0 / (omega1 - omega2.T)
            sum_part = x * plus * np.sin(total) + plus**2 * np.cos(total)
            different = x * minus * np.sin(difference) + minus**2 * np.cos(difference)
            return sum_part + np.where(omega1 == omega2.T, x**2 / 2 * np.cos(phi1 - phi2.T), different)

        return np.dot(r1, r2.T) / 2 * (end(self.upper) - end(self.lower))

    def _gram_gradients(self):
        """The derivatives of ``Gram_matrix`` with respect to the lengthscale and the period."""
        raise NotImplementedError

    def _basis(self, X):
        """The basis functions, shape ``(n, n_basis)``."""
        return self._cos(self.basis_alpha[None, :], self.basis_omega[None, :], self.basis_phi[None, :])(X)

    def _dbasis_dX(self, X):
        return self._cos(
            self.basis_alpha[None, :] * self.basis_omega[None, :],
            self.basis_omega[None, :],
            self.basis_phi[None, :] + np.pi / 2,
        )(X)

    def _dbasis_dperiod(self, X):
        # The basis functions depend on the period through ``X / period``.
        return -X / self.period * self._dbasis_dX(X)

    def K(self, X, X2=None):
        FX = self._basis(X)
        FX2 = FX if X2 is None else self._basis(X2)
        return mdot(FX, self.Gi, FX2.T)

    def Kdiag(self, X):
        FX = self._basis(X)
        return np.sum(np.dot(FX, self.Gi) * FX, axis=1)

    def _set_gradients(self, X, X2, left, right):
        """
        ``left`` is the gradient for the basis functions of ``X``, and ``right`` that for those of ``X2``.
        """
        FX = self._basis(X)
        dG_dlen, dG_dper = self._gram_gradients()
        # The covariance is FX Gi FX2', and dGi = -Gi dG Gi.
        dL_dG = -np.dot(np.dot(FX, self.Gi).T, left)
        self.variance.gradient = np.sum(left * FX) / self.variance
        self.lengthscale.gradient = np.sum(dL_dG * dG_dlen)
        self.period.gradient = (
            np.sum(dL_dG * dG_dper) + np.sum(left * self._dbasis_dperiod(X)) + np.sum(right * self._dbasis_dperiod(X2))
        )

    def update_gradients_full(self, dL_dK, X, X2=None):
        if X2 is None:
            X2 = X
        left = np.dot(dL_dK, np.dot(self._basis(X2), self.Gi))
        right = np.dot(dL_dK.T, np.dot(self._basis(X), self.Gi))
        self._set_gradients(X, X2, left, right)

    def update_gradients_diag(self, dL_dKdiag, X):
        left = dL_dKdiag[:, None] * np.dot(self._basis(X), self.Gi)
        self._set_gradients(X, X, left, left)

    def gradients_X(self, dL_dK, X, X2=None):
        if X2 is None:
            dL_dK, X2 = dL_dK + dL_dK.T, X
        left = np.dot(dL_dK, np.dot(self._basis(X2), self.Gi))
        return np.sum(left * self._dbasis_dX(X), axis=1)[:, None]

    def gradients_X_diag(self, dL_dKdiag, X):
        left = dL_dKdiag[:, None] * np.dot(self._basis(X), self.Gi)
        return 2.0 * np.sum(left * self._dbasis_dX(X), axis=1)[:, None]


class PeriodicExponential(Periodic):
    """
    Kernel of the periodic subspace (up to a given frequency) of a exponential
    (Matern 1/2) RKHS.

    Only defined for input_dim=1.
    """

    def __init__(
        self,
        input_dim=1,
        variance=1.0,
        lengthscale=1.0,
        period=2.0 * np.pi,
        n_freq=10,
        lower=0.0,
        upper=4 * np.pi,
        active_dims=None,
        name="periodic_exponential",
    ):
        super(PeriodicExponential, self).__init__(
            input_dim, variance, lengthscale, period, n_freq, lower, upper, active_dims, name
        )

    def to_dict(self):
        input_dict = super(PeriodicExponential, self)._save_to_input_dict()
        input_dict["class"] = "GPy.kern.PeriodicExponential"
        return input_dict

    def parameters_changed(self):
        self.a = [1.0 / self.lengthscale, 1.0]
        self.b = [1]

        self.basis_alpha = np.ones((self.n_basis,))
        self.basis_omega = (2 * np.pi * np.arange(1, self.n_freq + 1) / self.period).repeat(2)
        self.basis_phi = np.zeros(self.n_freq * 2)
        self.basis_phi[::2] = -np.pi / 2

        self.G = self.Gram_matrix()
        self.Gi = np.linalg.inv(self.G)

    def Gram_matrix(self):
        La = np.column_stack((self.a[0] * np.ones((self.n_basis, 1)), self.a[1] * self.basis_omega))
        Lo = np.column_stack((self.basis_omega, self.basis_omega))
        Lp = np.column_stack((self.basis_phi, self.basis_phi + np.pi / 2))
        r, omega, phi = self._cos_factorization(La, Lo, Lp)
        Gint = self._int_computation(r, omega, phi, r, omega, phi)
        Flower = np.array(self._cos(self.basis_alpha, self.basis_omega, self.basis_phi)(self.lower))[:, None]
        return self.lengthscale / (2 * self.variance) * Gint + 1.0 / self.variance * np.dot(Flower, Flower.T)

    @silence_errors
    def _gram_gradients(self):
        La = np.column_stack((self.a[0] * np.ones((self.n_basis, 1)), self.a[1] * self.basis_omega))
        Lo = np.column_stack((self.basis_omega, self.basis_omega))
        Lp = np.column_stack((self.basis_phi, self.basis_phi + np.pi / 2))
        r, omega, phi = self._cos_factorization(La, Lo, Lp)
        Gint = self._int_computation(r, omega, phi, r, omega, phi)

        Flower = np.array(self._cos(self.basis_alpha, self.basis_omega, self.basis_phi)(self.lower))[:, None]

        da_dlen = [-1.0 / self.lengthscale**2, 0.0]
        dLa_dlen = np.column_stack((da_dlen[0] * np.ones((self.n_basis, 1)), da_dlen[1] * self.basis_omega))
        r1, omega1, phi1 = self._cos_factorization(dLa_dlen, Lo, Lp)
        dGint_dlen = self._int_computation(r1, omega1, phi1, r, omega, phi)
        dGint_dlen = dGint_dlen + dGint_dlen.T
        dG_dlen = 1.0 / 2 * Gint + self.lengthscale / 2 * dGint_dlen
        dLa_dper = np.column_stack(
            (-self.a[0] * self.basis_omega / self.period, -self.a[1] * self.basis_omega**2 / self.period)
        )
        dLp_dper = np.column_stack((self.basis_phi + np.pi / 2, self.basis_phi + np.pi))
        r1, omega1, phi1 = self._cos_factorization(dLa_dper, Lo, dLp_dper)

        dLa_dper2 = np.column_stack(-self.a[1] * self.basis_omega / self.period)
        dLp_dper2 = np.column_stack(self.basis_phi + np.pi / 2)
        r2, omega2, phi2 = dLa_dper2.T, Lo[:, 0:1], dLp_dper2.T

        dGint_dper = self._int_x_computation(r, omega, phi, r1, omega1, phi1) + self._int_computation(
            r2, omega2, phi2, r, omega, phi
        )
        dGint_dper = dGint_dper + dGint_dper.T

        dFlower_dper = np.array(
            self._cos(
                -self.lower * self.basis_alpha * self.basis_omega / self.period,
                self.basis_omega,
                self.basis_phi + np.pi / 2,
            )(self.lower)
        )[:, None]

        dG_dper = (
            1.0
            / self.variance
            * (
                self.lengthscale / 2 * dGint_dper
                + self.b[0] * (np.dot(dFlower_dper, Flower.T) + np.dot(Flower, dFlower_dper.T))
            )
        )

        return dG_dlen / self.variance, dG_dper


class PeriodicMatern32(Periodic):
    """
    Kernel of the periodic subspace (up to a given frequency) of a Matern 3/2 RKHS. Only defined for input_dim=1.

    :param input_dim: the number of input dimensions
    :type input_dim: int
    :param variance: the variance of the Matern kernel
    :type variance: float
    :param lengthscale: the lengthscale of the Matern kernel
    :type lengthscale: np.ndarray of size (input_dim,)
    :param period: the period
    :type period: float
    :param n_freq: the number of frequencies considered for the periodic subspace
    :type n_freq: int
    :rtype: kernel object

    """

    def __init__(
        self,
        input_dim=1,
        variance=1.0,
        lengthscale=1.0,
        period=2.0 * np.pi,
        n_freq=10,
        lower=0.0,
        upper=4 * np.pi,
        active_dims=None,
        name="periodic_Matern32",
    ):
        super(PeriodicMatern32, self).__init__(
            input_dim, variance, lengthscale, period, n_freq, lower, upper, active_dims, name
        )

    def to_dict(self):
        input_dict = super(PeriodicMatern32, self)._save_to_input_dict()
        input_dict["class"] = "GPy.kern.PeriodicMatern32"
        return input_dict

    def parameters_changed(self):
        self.a = [3.0 / self.lengthscale**2, 2 * np.sqrt(3) / self.lengthscale, 1.0]
        self.b = [1, self.lengthscale**2 / 3]

        self.basis_alpha = np.ones((self.n_basis,))
        self.basis_omega = (2 * np.pi * np.arange(1, self.n_freq + 1) / self.period).repeat(2)
        self.basis_phi = np.zeros(self.n_freq * 2)
        self.basis_phi[::2] = -np.pi / 2

        self.G = self.Gram_matrix()
        self.Gi = np.linalg.inv(self.G)

    def Gram_matrix(self):
        La = np.column_stack(
            (self.a[0] * np.ones((self.n_basis, 1)), self.a[1] * self.basis_omega, self.a[2] * self.basis_omega**2)
        )
        Lo = np.column_stack((self.basis_omega, self.basis_omega, self.basis_omega))
        Lp = np.column_stack((self.basis_phi, self.basis_phi + np.pi / 2, self.basis_phi + np.pi))
        r, omega, phi = self._cos_factorization(La, Lo, Lp)
        Gint = self._int_computation(r, omega, phi, r, omega, phi)

        Flower = np.array(self._cos(self.basis_alpha, self.basis_omega, self.basis_phi)(self.lower))[:, None]
        F1lower = np.array(
            self._cos(self.basis_alpha * self.basis_omega, self.basis_omega, self.basis_phi + np.pi / 2)(self.lower)
        )[:, None]
        return (
            self.lengthscale**3 / (12 * np.sqrt(3) * self.variance) * Gint
            + 1.0 / self.variance * np.dot(Flower, Flower.T)
            + self.lengthscale**2 / (3.0 * self.variance) * np.dot(F1lower, F1lower.T)
        )

    @silence_errors
    def _gram_gradients(self):
        La = np.column_stack(
            (self.a[0] * np.ones((self.n_basis, 1)), self.a[1] * self.basis_omega, self.a[2] * self.basis_omega**2)
        )
        Lo = np.column_stack((self.basis_omega, self.basis_omega, self.basis_omega))
        Lp = np.column_stack((self.basis_phi, self.basis_phi + np.pi / 2, self.basis_phi + np.pi))
        r, omega, phi = self._cos_factorization(La, Lo, Lp)
        Gint = self._int_computation(r, omega, phi, r, omega, phi)

        Flower = np.array(self._cos(self.basis_alpha, self.basis_omega, self.basis_phi)(self.lower))[:, None]
        F1lower = np.array(
            self._cos(self.basis_alpha * self.basis_omega, self.basis_omega, self.basis_phi + np.pi / 2)(self.lower)
        )[:, None]

        da_dlen = [-6 / self.lengthscale**3, -2 * np.sqrt(3) / self.lengthscale**2, 0.0]
        db_dlen = [0.0, 2 * self.lengthscale / 3.0]
        dLa_dlen = np.column_stack(
            (da_dlen[0] * np.ones((self.n_basis, 1)), da_dlen[1] * self.basis_omega, da_dlen[2] * self.basis_omega**2)
        )
        r1, omega1, phi1 = self._cos_factorization(dLa_dlen, Lo, Lp)
        dGint_dlen = self._int_computation(r1, omega1, phi1, r, omega, phi)
        dGint_dlen = dGint_dlen + dGint_dlen.T
        dG_dlen = (
            self.lengthscale**2 / (4 * np.sqrt(3)) * Gint
            + self.lengthscale**3 / (12 * np.sqrt(3)) * dGint_dlen
            + db_dlen[0] * np.dot(Flower, Flower.T)
            + db_dlen[1] * np.dot(F1lower, F1lower.T)
        )
        dLa_dper = np.column_stack(
            (
                -self.a[0] * self.basis_omega / self.period,
                -self.a[1] * self.basis_omega**2 / self.period,
                -self.a[2] * self.basis_omega**3 / self.period,
            )
        )
        dLp_dper = np.column_stack((self.basis_phi + np.pi / 2, self.basis_phi + np.pi, self.basis_phi + np.pi * 3 / 2))
        r1, omega1, phi1 = self._cos_factorization(dLa_dper, Lo, dLp_dper)

        dLa_dper2 = np.column_stack(
            (-self.a[1] * self.basis_omega / self.period, -2 * self.a[2] * self.basis_omega**2 / self.period)
        )
        dLp_dper2 = np.column_stack((self.basis_phi + np.pi / 2, self.basis_phi + np.pi))
        r2, omega2, phi2 = self._cos_factorization(dLa_dper2, Lo[:, 0:2], dLp_dper2)

        dGint_dper = self._int_x_computation(r, omega, phi, r1, omega1, phi1) + self._int_computation(
            r2, omega2, phi2, r, omega, phi
        )
        dGint_dper = dGint_dper + dGint_dper.T

        dFlower_dper = np.array(
            self._cos(
                -self.lower * self.basis_alpha * self.basis_omega / self.period,
                self.basis_omega,
                self.basis_phi + np.pi / 2,
            )(self.lower)
        )[:, None]
        dF1lower_dper = np.array(
            self._cos(
                -self.lower * self.basis_alpha * self.basis_omega**2 / self.period,
                self.basis_omega,
                self.basis_phi + np.pi,
            )(self.lower)
            + self._cos(
                -self.basis_alpha * self.basis_omega / self.period, self.basis_omega, self.basis_phi + np.pi / 2
            )(self.lower)
        )[:, None]

        dG_dper = (
            1.0
            / self.variance
            * (
                self.lengthscale**3 / (12 * np.sqrt(3)) * dGint_dper
                + self.b[0] * (np.dot(dFlower_dper, Flower.T) + np.dot(Flower, dFlower_dper.T))
                + self.b[1] * (np.dot(dF1lower_dper, F1lower.T) + np.dot(F1lower, dF1lower_dper.T))
            )
        )

        return dG_dlen / self.variance, dG_dper


class PeriodicMatern52(Periodic):
    """
    Kernel of the periodic subspace (up to a given frequency) of a Matern 5/2 RKHS. Only defined for input_dim=1.

    :param input_dim: the number of input dimensions
    :type input_dim: int
    :param variance: the variance of the Matern kernel
    :type variance: float
    :param lengthscale: the lengthscale of the Matern kernel
    :type lengthscale: np.ndarray of size (input_dim,)
    :param period: the period
    :type period: float
    :param n_freq: the number of frequencies considered for the periodic subspace
    :type n_freq: int
    :rtype: kernel object

    """

    def __init__(
        self,
        input_dim=1,
        variance=1.0,
        lengthscale=1.0,
        period=2.0 * np.pi,
        n_freq=10,
        lower=0.0,
        upper=4 * np.pi,
        active_dims=None,
        name="periodic_Matern52",
    ):
        super(PeriodicMatern52, self).__init__(
            input_dim, variance, lengthscale, period, n_freq, lower, upper, active_dims, name
        )

    def to_dict(self):
        input_dict = super(PeriodicMatern52, self)._save_to_input_dict()
        input_dict["class"] = "GPy.kern.PeriodicMatern52"
        return input_dict

    def parameters_changed(self):
        self.a = [
            5 * np.sqrt(5) / self.lengthscale**3,
            15.0 / self.lengthscale**2,
            3 * np.sqrt(5) / self.lengthscale,
            1.0,
        ]
        self.b = [
            9.0 / 8,
            9 * self.lengthscale**4 / 200.0,
            3 * self.lengthscale**2 / 5.0,
            3 * self.lengthscale**2 / (5 * 8.0),
            3 * self.lengthscale**2 / (5 * 8.0),
        ]

        self.basis_alpha = np.ones((2 * self.n_freq,))
        self.basis_omega = (2 * np.pi * np.arange(1, self.n_freq + 1) / self.period).repeat(2)
        self.basis_phi = np.zeros(self.n_freq * 2)
        self.basis_phi[::2] = -np.pi / 2

        self.G = self.Gram_matrix()
        self.Gi = np.linalg.inv(self.G)

    def Gram_matrix(self):
        La = np.column_stack(
            (
                self.a[0] * np.ones((self.n_basis, 1)),
                self.a[1] * self.basis_omega,
                self.a[2] * self.basis_omega**2,
                self.a[3] * self.basis_omega**3,
            )
        )
        Lo = np.column_stack((self.basis_omega, self.basis_omega, self.basis_omega, self.basis_omega))
        Lp = np.column_stack(
            (self.basis_phi, self.basis_phi + np.pi / 2, self.basis_phi + np.pi, self.basis_phi + np.pi * 3 / 2)
        )
        r, omega, phi = self._cos_factorization(La, Lo, Lp)
        Gint = self._int_computation(r, omega, phi, r, omega, phi)

        Flower = np.array(self._cos(self.basis_alpha, self.basis_omega, self.basis_phi)(self.lower))[:, None]
        F1lower = np.array(
            self._cos(self.basis_alpha * self.basis_omega, self.basis_omega, self.basis_phi + np.pi / 2)(self.lower)
        )[:, None]
        F2lower = np.array(
            self._cos(self.basis_alpha * self.basis_omega**2, self.basis_omega, self.basis_phi + np.pi)(self.lower)
        )[:, None]
        lower_terms = (
            self.b[0] * np.dot(Flower, Flower.T)
            + self.b[1] * np.dot(F2lower, F2lower.T)
            + self.b[2] * np.dot(F1lower, F1lower.T)
            + self.b[3] * np.dot(F2lower, Flower.T)
            + self.b[4] * np.dot(Flower, F2lower.T)
        )
        return 3 * self.lengthscale**5 / (400 * np.sqrt(5) * self.variance) * Gint + 1.0 / self.variance * lower_terms

    @silence_errors
    def _gram_gradients(self):
        La = np.column_stack(
            (
                self.a[0] * np.ones((self.n_basis, 1)),
                self.a[1] * self.basis_omega,
                self.a[2] * self.basis_omega**2,
                self.a[3] * self.basis_omega**3,
            )
        )
        Lo = np.column_stack((self.basis_omega, self.basis_omega, self.basis_omega, self.basis_omega))
        Lp = np.column_stack(
            (self.basis_phi, self.basis_phi + np.pi / 2, self.basis_phi + np.pi, self.basis_phi + np.pi * 3 / 2)
        )
        r, omega, phi = self._cos_factorization(La, Lo, Lp)
        Gint = self._int_computation(r, omega, phi, r, omega, phi)

        Flower = np.array(self._cos(self.basis_alpha, self.basis_omega, self.basis_phi)(self.lower))[:, None]
        F1lower = np.array(
            self._cos(self.basis_alpha * self.basis_omega, self.basis_omega, self.basis_phi + np.pi / 2)(self.lower)
        )[:, None]
        F2lower = np.array(
            self._cos(self.basis_alpha * self.basis_omega**2, self.basis_omega, self.basis_phi + np.pi)(self.lower)
        )[:, None]

        da_dlen = [
            -3 * self.a[0] / self.lengthscale,
            -2 * self.a[1] / self.lengthscale,
            -self.a[2] / self.lengthscale,
            0.0,
        ]
        db_dlen = [
            0.0,
            4 * self.b[1] / self.lengthscale,
            2 * self.b[2] / self.lengthscale,
            2 * self.b[3] / self.lengthscale,
            2 * self.b[4] / self.lengthscale,
        ]
        dLa_dlen = np.column_stack(
            (
                da_dlen[0] * np.ones((self.n_basis, 1)),
                da_dlen[1] * self.basis_omega,
                da_dlen[2] * self.basis_omega**2,
                da_dlen[3] * self.basis_omega**3,
            )
        )
        r1, omega1, phi1 = self._cos_factorization(dLa_dlen, Lo, Lp)
        dGint_dlen = self._int_computation(r1, omega1, phi1, r, omega, phi)
        dGint_dlen = dGint_dlen + dGint_dlen.T
        dlower_terms_dlen = (
            db_dlen[0] * np.dot(Flower, Flower.T)
            + db_dlen[1] * np.dot(F2lower, F2lower.T)
            + db_dlen[2] * np.dot(F1lower, F1lower.T)
            + db_dlen[3] * np.dot(F2lower, Flower.T)
            + db_dlen[4] * np.dot(Flower, F2lower.T)
        )
        dG_dlen = (
            15 * self.lengthscale**4 / (400 * np.sqrt(5)) * Gint
            + 3 * self.lengthscale**5 / (400 * np.sqrt(5)) * dGint_dlen
            + dlower_terms_dlen
        )
        dLa_dper = np.column_stack(
            (
                -self.a[0] * self.basis_omega / self.period,
                -self.a[1] * self.basis_omega**2 / self.period,
                -self.a[2] * self.basis_omega**3 / self.period,
                -self.a[3] * self.basis_omega**4 / self.period,
            )
        )
        dLp_dper = np.column_stack(
            (self.basis_phi + np.pi / 2, self.basis_phi + np.pi, self.basis_phi + np.pi * 3 / 2, self.basis_phi)
        )
        r1, omega1, phi1 = self._cos_factorization(dLa_dper, Lo, dLp_dper)

        dLa_dper2 = np.column_stack(
            (
                -self.a[1] * self.basis_omega / self.period,
                -2 * self.a[2] * self.basis_omega**2 / self.period,
                -3 * self.a[3] * self.basis_omega**3 / self.period,
            )
        )
        dLp_dper2 = np.column_stack(
            (self.basis_phi + np.pi / 2, self.basis_phi + np.pi, self.basis_phi + np.pi * 3 / 2)
        )
        r2, omega2, phi2 = self._cos_factorization(dLa_dper2, Lo[:, 0:2], dLp_dper2)

        dGint_dper = self._int_x_computation(r, omega, phi, r1, omega1, phi1) + self._int_computation(
            r2, omega2, phi2, r, omega, phi
        )
        dGint_dper = dGint_dper + dGint_dper.T

        dFlower_dper = np.array(
            self._cos(
                -self.lower * self.basis_alpha * self.basis_omega / self.period,
                self.basis_omega,
                self.basis_phi + np.pi / 2,
            )(self.lower)
        )[:, None]
        dF1lower_dper = np.array(
            self._cos(
                -self.lower * self.basis_alpha * self.basis_omega**2 / self.period,
                self.basis_omega,
                self.basis_phi + np.pi,
            )(self.lower)
            + self._cos(
                -self.basis_alpha * self.basis_omega / self.period, self.basis_omega, self.basis_phi + np.pi / 2
            )(self.lower)
        )[:, None]
        dF2lower_dper = np.array(
            self._cos(
                -self.lower * self.basis_alpha * self.basis_omega**3 / self.period,
                self.basis_omega,
                self.basis_phi + np.pi * 3 / 2,
            )(self.lower)
            + self._cos(
                -2 * self.basis_alpha * self.basis_omega**2 / self.period, self.basis_omega, self.basis_phi + np.pi
            )(self.lower)
        )[:, None]

        dlower_terms_dper = (
            self.b[0] * np.dot(dFlower_dper, Flower.T)
            + self.b[1] * np.dot(dF2lower_dper, F2lower.T)
            + self.b[2] * np.dot(dF1lower_dper, F1lower.T)
            + self.b[3] * (np.dot(dF2lower_dper, Flower.T) + np.dot(F2lower, dFlower_dper.T))
        )
        dlower_terms_dper = dlower_terms_dper + dlower_terms_dper.T

        dG_dper = 1.0 / self.variance * (3 * self.lengthscale**5 / (400 * np.sqrt(5)) * dGint_dper + dlower_terms_dper)
        return dG_dlen / self.variance, dG_dper


class Aperiodic(Kern):
    """What is left of a Matérn kernel, ``whole_kern``, without its periodic part, ``per_kern``."""

    def parameters_changed(self):
        self.whole_kern.variance = self.variance * 1.0
        self.per_kern.variance = self.variance * 1.0
        self.whole_kern.lengthscale = self.lengthscale * 1.0
        self.per_kern.lengthscale = self.lengthscale * 1.0
        self.per_kern.period = self.period * 1.0

    def K(self, X, X2=None):
        return self.whole_kern.K(X, X2) - self.per_kern.K(X, X2)

    def Kdiag(self, X):
        return self.whole_kern.Kdiag(X) - self.per_kern.Kdiag(X)

    def update_gradients_full(self, dL_dK, X, X2=None):
        self.whole_kern.update_gradients_full(dL_dK, X, X2)
        self.per_kern.update_gradients_full(-dL_dK, X, X2)
        self._add_gradients()

    def _add_gradients(self):
        self.variance.gradient = self.whole_kern.variance.gradient + self.per_kern.variance.gradient
        self.lengthscale.gradient = self.whole_kern.lengthscale.gradient + self.per_kern.lengthscale.gradient
        self.period.gradient = self.per_kern.period.gradient

    def update_gradients_diag(self, dL_dKdiag, X):
        self.whole_kern.update_gradients_diag(dL_dKdiag, X)
        self.per_kern.update_gradients_diag(-dL_dKdiag, X)
        self._add_gradients()

    def gradients_X(self, dL_dK, X, X2=None):
        return self.whole_kern.gradients_X(dL_dK, X, X2) - self.per_kern.gradients_X(dL_dK, X, X2)

    def gradients_X_diag(self, dL_dKdiag, X):
        return self.whole_kern.gradients_X_diag(dL_dKdiag, X) - self.per_kern.gradients_X_diag(dL_dKdiag, X)


class AperiodicMatern32(Aperiodic):
    """
    Aperiodic complement of :class:`PeriodicMatern32` in a Matérn 3/2 RKHS:
    ``k_a = k - k_p``. Only defined for ``input_dim=1``.

    Following Durrande, Hensman, Rattray & Lawrence (2016), PeerJ Computer
    Science 2:e50, https://doi.org/10.7717/peerj-cs.50
    """

    def __init__(
        self,
        input_dim=1,
        variance=1.0,
        lengthscale=1.0,
        period=2.0 * np.pi,
        n_freq=10,
        lower=0.0,
        upper=4 * np.pi,
        active_dims=None,
        name="aperiodic_Matern32",
    ):
        assert input_dim == 1, "Aperiodic Matérn kernels are only defined for input_dim=1"
        self.n_freq = int(n_freq)
        self.lower = float(lower)
        self.upper = float(upper)
        self.per_kern = PeriodicMatern32(
            input_dim,
            variance,
            lengthscale,
            period,
            n_freq,
            lower,
            upper,
            None,  # the inputs are already sliced
            name="dummy_periodic_Matern32",
        )
        from .stationary import Matern32

        self.whole_kern = Matern32(input_dim, variance, lengthscale, name="dummy_Matern32")
        super(AperiodicMatern32, self).__init__(input_dim, active_dims, name)
        self.variance = Param("variance", np.float64(variance), Logexp())
        self.lengthscale = Param("lengthscale", np.float64(lengthscale), Logexp())
        self.period = Param("period", np.float64(period), Logexp())
        self.link_parameters(self.variance, self.lengthscale, self.period)

    def to_dict(self):
        input_dict = super(AperiodicMatern32, self)._save_to_input_dict()
        input_dict["class"] = "GPy.kern.AperiodicMatern32"
        input_dict["variance"] = float(np.asarray(self.variance).squeeze())
        input_dict["lengthscale"] = float(np.asarray(self.lengthscale).squeeze())
        input_dict["period"] = float(np.asarray(self.period).squeeze())
        input_dict["n_freq"] = int(self.n_freq)
        input_dict["lower"] = float(self.lower)
        input_dict["upper"] = float(self.upper)
        return input_dict

    @staticmethod
    def _build_from_input_dict(kernel_class, input_dict):
        input_dict.pop("useGPU", None)
        return kernel_class(**input_dict)


class AperiodicMatern52(Aperiodic):
    """
    Aperiodic complement of :class:`PeriodicMatern52` in a Matérn 5/2 RKHS:
    ``k_a = k - k_p``. Only defined for ``input_dim=1``.

    Following Durrande, Hensman, Rattray & Lawrence (2016), PeerJ Computer
    Science 2:e50, https://doi.org/10.7717/peerj-cs.50
    """

    def __init__(
        self,
        input_dim=1,
        variance=1.0,
        lengthscale=1.0,
        period=2.0 * np.pi,
        n_freq=10,
        lower=0.0,
        upper=4 * np.pi,
        active_dims=None,
        name="aperiodic_Matern52",
    ):
        assert input_dim == 1, "Aperiodic Matérn kernels are only defined for input_dim=1"
        self.n_freq = int(n_freq)
        self.lower = float(lower)
        self.upper = float(upper)
        self.per_kern = PeriodicMatern52(
            input_dim,
            variance,
            lengthscale,
            period,
            n_freq,
            lower,
            upper,
            None,  # the inputs are already sliced
            name="dummy_periodic_Matern52",
        )
        from .stationary import Matern52

        self.whole_kern = Matern52(input_dim, variance, lengthscale, name="dummy_Matern52")
        super(AperiodicMatern52, self).__init__(input_dim, active_dims, name)
        self.variance = Param("variance", np.float64(variance), Logexp())
        self.lengthscale = Param("lengthscale", np.float64(lengthscale), Logexp())
        self.period = Param("period", np.float64(period), Logexp())
        self.link_parameters(self.variance, self.lengthscale, self.period)

    def to_dict(self):
        input_dict = super(AperiodicMatern52, self)._save_to_input_dict()
        input_dict["class"] = "GPy.kern.AperiodicMatern52"
        input_dict["variance"] = float(np.asarray(self.variance).squeeze())
        input_dict["lengthscale"] = float(np.asarray(self.lengthscale).squeeze())
        input_dict["period"] = float(np.asarray(self.period).squeeze())
        input_dict["n_freq"] = int(self.n_freq)
        input_dict["lower"] = float(self.lower)
        input_dict["upper"] = float(self.upper)
        return input_dict

    @staticmethod
    def _build_from_input_dict(kernel_class, input_dict):
        input_dict.pop("useGPU", None)
        return kernel_class(**input_dict)
