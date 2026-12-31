"""Input gradients shared by the kernels for first- and second-order differential equations (CIP-0018 Phase 2)."""

import numpy as np

from .kern import Kern


class EQODEInputGradients(Kern):
    """
    The gradients for time of ``EQ_ODE1`` and ``EQ_ODE2``.

    An output is the response of a linear system, at rest at time zero, to latent forces with a stationary
    covariance. Moving both times of a covariance by the same amount then only changes it through what happens at
    time zero, so for the impulse response ``G``, an output ``f`` and a force ``u``::

        dKfu(t, z)/dt + dKfu(t, z)/dz = W G(t) k(0, z)
        dKff(t, t)/dt = 2 sum_q W_q G(t) Kfu_q(t, 0)

    A subclass has ``_impulse_response``, ``_Kfu``, ``_gkfu_z`` and ``_kff_dt1``. The second input dimension is an
    index, and its gradient is zero.
    """

    def _impulse_response(self, t, index):
        """``G(t)`` of the output ``index`` for each time, shape ``(n,)``."""
        raise NotImplementedError

    def _output_index(self, X):
        return np.int_(np.round(X[:, 1])).reshape(-1)

    def _dK_dt(self, X, X2):
        """The derivative of ``K(X, X2)`` for the times of ``X``, shape ``(n, m)``."""
        t, t2 = X[:, 0], X2[:, 0]
        index, index2 = self._output_index(X), self._output_index(X2)
        groups = [(int(d), np.where(index == d)[0]) for d in np.unique(index)]
        groups2 = [(int(d), np.where(index2 == d)[0]) for d in np.unique(index2)]
        lengthscale = self.lengthscale.values
        dK = np.zeros((X.shape[0], X2.shape[0]))
        for d, i in groups:
            for d2, i2 in groups2:
                q, q2 = d - self.output_dim, d2 - self.output_dim
                if q < 0 and q2 < 0:
                    block = self._kff_dt1(t[i], d, t2[i2], d2)
                elif q < 0:
                    start = self.W.values[d, q2] * self._impulse_response(t[i], index[i])
                    at_zero = np.exp(-((t2[i2] / lengthscale[q2]) ** 2))
                    block = np.outer(start, at_zero) - self._gkfu_z(
                        X[i], index[i], X2[i2], index2[i2] - self.output_dim
                    )
                elif q2 < 0:
                    block = self._gkfu_z(X2[i2], index2[i2], X[i], index[i] - self.output_dim).T
                elif q == q2:
                    r = (t[i][:, None] - t2[i2][None, :]) / lengthscale[q]
                    block = -2.0 * r / lengthscale[q] * np.exp(-(r**2))
                else:
                    continue
                dK[np.ix_(i, i2)] = block
        return dK

    def gradients_X(self, dL_dK, X, X2=None):
        X = getattr(X, "values", X)
        X2 = getattr(X2, "values", X2)
        if X2 is None:
            dL_dK, X2 = dL_dK + dL_dK.T, X
        gX = np.zeros(X.shape)
        gX[:, 0] = np.sum(dL_dK * self._dK_dt(X, X2), axis=1)
        return gX

    def gradients_X_diag(self, dL_dKdiag, X):
        X = getattr(X, "values", X)
        gX = np.zeros(X.shape)
        index = self._output_index(X)
        out = np.where(index < self.output_dim)[0]  # the variance of a latent force is constant
        if out.size:
            X_out, index = X[out], index[out]
            forces = np.arange(self.rank)
            Kfu = self._Kfu(X_out, index, np.zeros((self.rank, 2)), forces)
            dK = 2.0 * self._impulse_response(X_out[:, 0], index) * np.sum(self.W.values[index] * Kfu, axis=1)
            gX[out, 0] = np.asarray(dL_dKdiag).reshape(-1)[out] * dK
        return gX
