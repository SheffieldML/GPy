"""Gradients shared by the ``ODE_*`` kernels (CIP-0018 Phase 4)."""

import numpy as np

from ...util.multioutput import index_to_groups
from .kern import Kern


class ODEGradients(Kern):
    """
    Input gradients, and parameter gradients of the diagonal, for a kernel of two outputs.

    The last input is the index of the output, and the covariance depends on the other inputs through their
    differences. The variance of an output is then the same for every input.
    """

    def _dK_dX(self, X, X2):
        """The derivative of ``K(X, X2)`` for each input of ``X`` but the index, shape ``(n, m, input_dim - 1)``."""
        raise NotImplementedError

    def _variance_gradients(self):
        """Pairs of a parameter, and the derivatives for it of the variances of the two outputs."""
        raise NotImplementedError

    def gradients_X(self, dL_dK, X, X2=None):
        if X2 is None:
            dL_dK, X2 = dL_dK + dL_dK.T, X
        target = np.zeros(X.shape)
        target[:, :-1] = np.einsum("nm,nmq->nq", dL_dK, self._dK_dX(X, X2))
        return target

    def gradients_X_diag(self, dL_dKdiag, X):
        return np.zeros(X.shape)

    def update_gradients_diag(self, dL_dKdiag, X):
        groups = index_to_groups(X[:, -1])
        if len(groups) > 2:
            raise ValueError("invalid input/output index")
        totals = [np.sum(np.asarray(dL_dKdiag)[group]) for group in groups]
        for param, gradients in self._variance_gradients():
            param.gradient = sum(total * np.sum(g) for total, g in zip(totals, gradients, strict=False))


class DrivenODEGradients(ODEGradients):
    """
    The gradients of ``ODE_UY`` and ``ODE_UYC``.

    The second output ``y`` is driven by the first, ``u``, as ``dy/dt = s u - y / lengthscale_Y``. So the
    derivative of a covariance of ``y`` is a sum of two other covariances.
    """

    def _rates(self):
        return np.sqrt(3) / self.lengthscale_U.values, 1.0 / self.lengthscale_Y.values

    def _dK_dX(self, X, X2):
        index, index2 = X[:, -1].astype(int), X2[:, -1].astype(int)
        lu, ly = self._rates()
        s = np.sqrt(2.0 * self.variance_Y.values * ly)
        d = X[:, :1] - X2[:, :1].T
        decay = self.variance_U.values * np.exp(-lu * np.abs(d))
        K_uu = (1.0 + lu * np.abs(d)) * decay
        K = self.K(X, X2)

        dK = np.where(index2 == 0, -(lu**2) * d * decay, ly * K - s * K_uu)  # the rows of u
        y = index == 1
        if y.any():
            X_u = X[y].copy()
            X_u[:, -1] = 0
            K_u = np.where(index2 == 0, K_uu[y], self.K(X_u, X2))  # without the bias of ODE_UYC
            dK[y] = s * K_u - ly * K[y]
        return dK[:, :, None]

    def _variance_gradients(self):
        lu, ly = self._rates()
        Vu, Vy = self.variance_U.values, self.variance_Y.values
        response = (4.0 * lu + 2.0 * ly) / (lu + ly) ** 2
        dlu, dly = -lu / self.lengthscale_U.values, -ly / self.lengthscale_Y.values
        return [
            (self.variance_U, (1.0, Vy * response)),
            (self.variance_Y, (0.0, Vu * response)),
            (self.lengthscale_U, (0.0, Vu * Vy * -4.0 * lu / (lu + ly) ** 3 * dlu)),
            (self.lengthscale_Y, (0.0, -Vu * Vy * (6.0 * lu + 2.0 * ly) / (lu + ly) ** 3 * dly)),
        ]


def gaussian_derivatives(d, rate, order):
    """``exp(-rate d^2)`` and its derivatives for ``d``, up to ``order``."""
    derivatives = [np.exp(-rate * d**2)]
    previous = 0.0
    for n in range(order):
        derivatives.append(-2.0 * rate * (d * derivatives[n] + n * previous))
        previous = derivatives[n]
    return derivatives
