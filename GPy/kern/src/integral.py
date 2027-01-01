# Written by Mike Smith michaeltsmith.org.uk

import math

import numpy as np
from scipy.special import erf

from GPy.core.parameterization.transformations import Logexp
from ...core.parameterization import Param
from .kern import Kern


class IntegratedRBF(Kern):
    """
    Base class of the kernels for the integral of a function with an RBF covariance.

    We have a latent function and an output function, which is the integral of the latent function between limits.
    ``K`` and ``Kdiag`` return the covariances that GP regression needs:

      - ``K(X)`` is the covariance between values of the output function, K_xx
      - ``K(X, X2)`` is the covariance between the output function at X and the latent function at X2, K_xf
      - ``Kdiag(X)`` is the variance of the latent function, K_ff. It is only used for prediction, and
        $K_{ff}^{post} = K_{ff} - K_{fx} K_{xx}^{-1} K_{xf}$

    The gradients follow the same convention. A subclass has ``_limits``.
    """

    def __init__(self, input_dim, variances=None, lengthscale=None, ARD=False, active_dims=None, name="integral"):
        super(IntegratedRBF, self).__init__(input_dim, active_dims, name)

        lengthscale = np.ones(1) if lengthscale is None else np.asarray(lengthscale)

        # Logexp - transforms to allow positive only values...
        self.lengthscale = Param("lengthscale", lengthscale, Logexp())
        self.variances = Param("variances", variances, Logexp())
        self.link_parameters(self.variances, self.lengthscale)

    def _limits(self):
        """The columns of X with the end and the start of each integral. The start is zero if its column is None."""
        raise NotImplementedError

    # useful little functions to help calculate the covariances.
    def g(self, z):
        return z * np.sqrt(math.pi) * erf(z) + np.exp(-(z**2))

    def h(self, z):
        return 0.5 * z * np.sqrt(math.pi) * erf(z) + np.exp(-(z**2))

    def dk_dl(self, t, tprime, s, sprime, l):
        """Derivative of k_xx for the lengthscale."""
        return l * (
            self.h((t - sprime) / l) - self.h((t - tprime) / l) + self.h((tprime - s) / l) - self.h((s - sprime) / l)
        )

    def k_xx(self, t, tprime, s, sprime, l):
        """Covariance between observed values.

        s and t are one domain of the integral (i.e. the integral between s and t)
        sprime and tprime are another domain of the integral (i.e. the integral between sprime and tprime)

        We're interested in how correlated these two integrals are.

        Note: We've not multiplied by the variance, this is done in K."""
        return (
            0.5
            * (l**2)
            * (
                self.g((t - sprime) / l)
                + self.g((tprime - s) / l)
                - self.g((t - tprime) / l)
                - self.g((s - sprime) / l)
            )
        )

    def k_ff(self, t, tprime, l):
        """Doesn't need s or sprime as we're looking at the 'derivatives', so no domains over which to integrate are required"""
        return np.exp(-((t - tprime) ** 2) / (l**2))  # rbf

    def k_xf(self, t, tprime, s, l):
        """Covariance between the gradient (latent value) and the actual (observed) value.

        The latent value is at tprime, and has no domain over which it is integrated."""
        return 0.5 * np.sqrt(math.pi) * l * (erf((t - tprime) / l) + erf((tprime - s) / l))

    def _integrals(self, X, X2):
        """The limits (t, s) of X, those of X2 in the shape of a row, and the lengthscale, for each integral."""
        for (end, start), l in zip(self._limits(), self.lengthscale.values, strict=False):
            t, t2 = X[:, end][:, None], X2[:, end][None, :]
            if start is None:
                yield t, np.zeros_like(t), t2, np.zeros_like(t2), l
            else:
                yield t, X[:, start][:, None], t2, X2[:, start][None, :], l

    def _factors(self, X, X2):
        """The covariance for each integral, without the variance. Their product is the covariance."""
        if X2 is None:
            return [IntegratedRBF.k_xx(self, t, t2, s, s2, l) for t, s, t2, s2, l in self._integrals(X, X)]
        return [IntegratedRBF.k_xf(self, t, t2, s, l) for t, s, t2, _, l in self._integrals(X, X2)]

    def _weights(self, dL_dK, factors):
        """dL_dK, times the variance and the factors of the other integrals, for each integral."""
        for i in range(len(factors)):
            weight = self.variances.values[0] * dL_dK
            for j, factor in enumerate(factors):
                if j != i:
                    weight = weight * factor
            yield weight

    def K(self, X, X2=None):
        return self.variances.values[0] * np.prod(self._factors(X, X2), axis=0)

    def Kdiag(self, X):
        return np.full(X.shape[0], self.variances.values[0])

    def update_gradients_full(self, dL_dK, X, X2=None):
        factors = self._factors(X, X2)
        self.variances.gradient = np.sum(dL_dK * np.prod(factors, axis=0))
        gradient = np.zeros(self.lengthscale.size)
        terms = zip(self._weights(dL_dK, factors), factors, self._integrals(X, X if X2 is None else X2), strict=True)
        for i, (weight, factor, (t, s, t2, s2, l)) in enumerate(terms):
            if X2 is None:
                dK_dl = IntegratedRBF.dk_dl(self, t, t2, s, s2, l)
            else:
                a, b = (t - t2) / l, (t2 - s) / l
                dK_dl = factor / l - a * np.exp(-(a**2)) - b * np.exp(-(b**2))
            gradient[i] = np.sum(weight * dK_dl)
        self.lengthscale.gradient = gradient

    def update_gradients_diag(self, dL_dKdiag, X):
        self.variances.gradient = np.sum(dL_dKdiag)
        self.lengthscale.gradient = 0.0

    def gradients_X(self, dL_dK, X, X2=None):
        target = np.zeros(X.shape)
        factors = self._factors(X, X2)
        if X2 is None:
            dL_dK = dL_dK + dL_dK.T
        terms = zip(
            self._limits(), self._weights(dL_dK, factors), self._integrals(X, X if X2 is None else X2), strict=False
        )
        for (end, start), weight, (t, s, t2, s2, l) in terms:
            # The derivative of an integral for its end is the function there
            for column, x, sign in ((end, t, 1.0), (start, s, -1.0)):
                if column is not None:
                    dK = IntegratedRBF.k_xf(self, t2, x, s2, l) if X2 is None else self.k_ff(x, t2, l)
                    target[:, column] += sign * np.sum(weight * dK, axis=1)
        return target

    def gradients_X_diag(self, dL_dKdiag, X):
        return np.zeros(X.shape)


class Integral(IntegratedRBF):
    """
    Integral kernel between zero and the input.
    """

    def _limits(self):
        return [(0, None)]

    def dk_dl(self, t, tprime, l):
        return super(Integral, self).dk_dl(t, tprime, 0.0, 0.0, l)

    def k_xx(self, t, tprime, l):
        return super(Integral, self).k_xx(t, tprime, 0.0, 0.0, l)

    def k_xf(self, t, tprime, l):
        return super(Integral, self).k_xf(t, tprime, 0.0, l)
