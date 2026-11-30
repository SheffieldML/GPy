# Copyright (c) 2014, Cristian Guarnizo.
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np
from ...util.rng import as_rng
from scipy.special import erf
from ...util.gaussian_special import erfcx
from .kern import Kern
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp
from GPy.core.parameterization.caching import Cache_this


class EQ_ODE1(Kern):
    """
    Latent Force Model (LFM) kernel for first-order differential equations (Single Input Motif - SIM).

    This kernel implements the covariance function for first-order differential equations driven by
    an exponentiated quadratic (RBF) covariance, which is the foundation of Latent Force Models.

    The outputs of this kernel have the form:
    .. math::
       \\frac{\\text{d}y_j}{\\text{d}t} = \\sum_{i=1}^R w_{j,i} u_i(t-\\delta_j) - d_jy_j(t)

    where :math:`R` is the rank of the system, :math:`w_{j,i}` is the sensitivity of the :math:`j`th output
    to the :math:`i`th latent function, :math:`d_j` is the decay rate of the :math:`j`th output and
    :math:`u_i(t)` are independent latent Gaussian processes governed by an exponentiated quadratic covariance.

    This kernel is equivalent to the SIM (Single Input Motif) kernel from the GPmat toolbox and
    implements the mathematical framework described in:

    - Lawrence et al. (2006): "Modelling transcriptional regulation using Gaussian Processes"

    :param input_dim: Input dimension (must be 2: time + output index)
    :type input_dim: int
    :param output_dim: Number of outputs driven by latent function
    :type output_dim: int
    :param rank: Number of latent forces. If rank > 1, there are multiple latent forces independently driving the system
    :type rank: int
    :param W: Sensitivity matrix of each output to the latent driving functions (output_dim x rank)
    :type W: ndarray
    :param lengthscale: Lengthscale(s) of the RBF kernel for latent forces
    :type lengthscale: float or array
    :param decay: Decay rates for the first order system (array of length output_dim)
    :type decay: array
    :param active_dims: Active dimensions for the kernel
    :type active_dims: array
    :param name: Name of the kernel
    :type name: str

    .. Note: See first order differential equation examples in GPy.examples.regression for usage examples.
    .. Note: This kernel requires input_dim=2 where the first dimension is time and the second is the output index.
    """

    def __init__(
        self,
        input_dim=2,
        output_dim=1,
        rank=1,
        W=None,
        lengthscale=None,
        decay=None,
        active_dims=None,
        name="eq_ode1",
        rng=None,
    ):
        rng_gen = as_rng(rng)
        assert input_dim == 2, "only defined for 1 input dims"
        super(EQ_ODE1, self).__init__(input_dim=input_dim, active_dims=active_dims, name=name)

        self.rank = rank
        self.output_dim = output_dim

        if lengthscale is None:
            lengthscale = 0.5 + rng_gen.random(size=(self.rank,))
        else:
            lengthscale = np.asarray(lengthscale)
            assert lengthscale.size in [1, self.rank], "Bad number of lengthscales"
            if lengthscale.size != self.rank:
                lengthscale = np.ones(self.rank) * lengthscale

        if W is None:
            W = 0.5 * rng_gen.standard_normal(size=(self.output_dim, self.rank)) / np.sqrt(self.rank)
        else:
            assert W.shape == (self.output_dim, self.rank)

        if decay is None:
            decay = np.ones(self.output_dim)
        else:
            decay = np.asarray(decay)
            assert decay.size in [1, self.output_dim], "Bad number of decay"
            if decay.size != self.output_dim:
                decay = np.ones(self.output_dim) * decay

        #        if kappa is None:
        #            self.kappa = np.ones(self.output_dim)
        #        else:
        #            kappa = np.asarray(kappa)
        #            assert kappa.size in [1, self.output_dim], "Bad number of kappa"
        #            if decay.size != self.output_dim:
        #                decay = np.ones(self.output_dim)*kappa

        # self.kappa = Param('kappa', kappa, Logexp())
        # self.delay = Param('delay', delay, Logexp())
        # self.is_normalized = True
        # self.is_stationary = False
        # self.gaussian_initial = False

        self.lengthscale = Param("lengthscale", lengthscale, Logexp())
        self.decay = Param("decay", decay, Logexp())
        self.W = Param("W", W)
        self.link_parameters(self.lengthscale, self.decay, self.W)

    @Cache_this(limit=3)
    def K(self, X, X2=None):
        if hasattr(X, "values"):
            X = X.values
        index = np.int_(np.round(X[:, 1])).reshape(-1)
        is_lat1 = index >= self.output_dim
        if X2 is None:
            if np.all(is_lat1):
                return self._Kuu(X, index - self.output_dim)
            if not np.any(is_lat1):
                return self._Kff(X, index)
            # Mixed outputs and latent forces
            n = X.shape[0]
            K = np.empty((n, n), dtype=float)
            out_i = np.where(~is_lat1)[0]
            lat_i = np.where(is_lat1)[0]
            X_out, idx_out = X[out_i], index[out_i]
            X_lat, idx_lat = X[lat_i], index[lat_i] - self.output_dim
            K[np.ix_(out_i, out_i)] = self._Kff(X_out, idx_out)
            K[np.ix_(lat_i, lat_i)] = self._Kuu(X_lat, idx_lat)
            Kfu = self._Kfu(X_out, idx_out, X_lat, idx_lat)
            K[np.ix_(out_i, lat_i)] = Kfu
            K[np.ix_(lat_i, out_i)] = Kfu.T
            return K
        else:
            if hasattr(X2, "values"):
                X2 = X2.values
            index2 = np.int_(np.round(X2[:, 1])).reshape(-1)
            is_lat2 = index2 >= self.output_dim
            all_lat1, no_lat1 = bool(np.all(is_lat1)), not bool(np.any(is_lat1))
            all_lat2, no_lat2 = bool(np.all(is_lat2)), not bool(np.any(is_lat2))
            if no_lat1 and all_lat2:
                return self._Kfu(X, index, X2, index2 - self.output_dim)
            if all_lat1 and no_lat2:
                return self._Kfu(X2, index2, X, index - self.output_dim).T
            if all_lat1 and all_lat2:
                return self._Kusu(X, index - self.output_dim, X2, index2 - self.output_dim)
            if no_lat1 and no_lat2:
                return self._Kff(X, index, X2, index2)
            # General mixed-index cross covariance
            K = np.empty((X.shape[0], X2.shape[0]), dtype=float)
            out1, lat1 = np.where(~is_lat1)[0], np.where(is_lat1)[0]
            out2, lat2 = np.where(~is_lat2)[0], np.where(is_lat2)[0]
            if out1.size and out2.size:
                K[np.ix_(out1, out2)] = self._Kff(X[out1], index[out1], X2[out2], index2[out2])
            if out1.size and lat2.size:
                K[np.ix_(out1, lat2)] = self._Kfu(X[out1], index[out1], X2[lat2], index2[lat2] - self.output_dim)
            if lat1.size and out2.size:
                K[np.ix_(lat1, out2)] = self._Kfu(X2[out2], index2[out2], X[lat1], index[lat1] - self.output_dim).T
            if lat1.size and lat2.size:
                K[np.ix_(lat1, lat2)] = self._Kusu(
                    X[lat1], index[lat1] - self.output_dim, X2[lat2], index2[lat2] - self.output_dim
                )
            return K

    # Calculate the covariance function for diag(Kff(X,X))
    def Kdiag(self, X):
        if hasattr(X, "values"):
            X = X.values
        index = np.int_(np.round(X[:, 1])).reshape(-1)
        is_lat = index >= self.output_dim
        if np.all(is_lat):
            return np.ones(X.shape[0], dtype=float)
        if not np.any(is_lat):
            return np.sum(self._Kdiag(X), axis=1)
        out = np.ones(X.shape[0], dtype=float)
        out_i = np.where(~is_lat)[0]
        out[out_i] = np.sum(self._Kdiag(X[out_i]), axis=1)
        return out

    def _Kdiag(self, X):
        # This way is not working, indexes are lost after using k._slice_X
        # index = np.asarray(X, dtype=int)
        # index = index.reshape(index.size,)
        if hasattr(X, "values"):
            X = X.values
        index = np.int_(X[:, 1])
        index = index.reshape(
            index.size,
        )

        # terms that move along t
        t = X[:, 0].reshape(X.shape[0], 1)
        d = np.unique(index)  # Output Indexes
        B = self.decay.values[d]
        S = self.W.values[d, :]
        # Index transformation
        indd = np.arange(self.output_dim)
        indd[d] = np.arange(d.size)
        index = indd[index]

        B = B.reshape(B.size, 1)
        # Terms that move along q
        lq = self.lengthscale.values.reshape(1, self.rank)
        S2 = S * S
        kdiag = np.empty((t.size,))

        # Dx1 terms
        c0 = (S2 / B) * ((0.5 * np.sqrt(np.pi)) * lq)

        # DxQ terms
        nu = lq * (B * 0.5)
        nu2 = nu * nu
        # Nx1 terms
        gamt = -2.0 * B
        gamt = gamt[index] * t

        # NxQ terms
        t_lq = t / lq

        # Upsilon Calculations
        # Using wofz
        # erfnu = erf(nu)

        upm = np.exp(nu2[index, :] + lnDifErf(nu[index, :], t_lq + nu[index, :]))
        upm[t[:, 0] == 0, :] = 0.0

        upv = np.exp(nu2[index, :] + gamt + lnDifErf(-t_lq + nu[index, :], nu[index, :]))
        upv[t[:, 0] == 0, :] = 0.0

        # Covariance calculation
        # kdiag = np.sum(c0[index, :]*(upm-upv), axis=1)
        kdiag = c0[index, :] * (upm - upv)
        return kdiag

    def _Kff(self, X, index, X2=None, index2=None):
        """Full output-to-output covariance matrix K_ff(X, X2)."""
        sym = X2 is None
        if sym:
            X2 = X
            index2 = index
        t1_all = X[:, 0]
        t2_all = X2[:, 0]
        K = np.zeros((X.shape[0], X2.shape[0]), dtype=float)
        D_vals = self.decay.values
        W_vals = self.W.values
        lq_vals = self.lengthscale.values
        half_sqrt_pi = 0.5 * np.sqrt(np.pi)

        uniq1 = np.unique(index)
        uniq2 = uniq1 if sym else np.unique(index2)
        pos1 = {int(d): np.where(index == d)[0] for d in uniq1}
        pos2 = pos1 if sym else {int(d): np.where(index2 == d)[0] for d in uniq2}

        for d1 in uniq1:
            d1 = int(d1)
            i1 = pos1[d1]
            t1 = t1_all[i1]
            D1 = float(D_vals[d1])
            for d2 in uniq2:
                d2 = int(d2)
                if sym and d2 < d1:
                    continue
                i2 = pos2[d2]
                t2 = t2_all[i2]
                D2 = float(D_vals[d2])
                block = np.zeros((i1.size, i2.size), dtype=float)
                for q in range(self.rank):
                    w12 = float(W_vals[d1, q]) * float(W_vals[d2, q])
                    if w12 == 0.0:
                        continue
                    lq = float(lq_vals[q])
                    h12 = _sim_h(t1[:, None], t2[None, :], D1, D2, lq)
                    if sym and d1 == d2:
                        H = h12 + h12.T
                    else:
                        h21 = _sim_h(t2[:, None], t1[None, :], D2, D1, lq)
                        H = h12 + h21.T
                    block += (w12 * half_sqrt_pi * lq) * H
                K[np.ix_(i1, i2)] = block
                if sym and d2 > d1:
                    K[np.ix_(i2, i1)] = block.T
        return K

    def _accumulate_kff_gradients(self, dL_dK, X, index, X2, index2):
        """Accumulate gradients into decay, W, and lengthscale from an output-output block."""
        t1_all = X[:, 0]
        t2_all = X2[:, 0]
        D_vals = self.decay.values
        W_vals = self.W.values
        lq_vals = self.lengthscale.values
        half_sqrt_pi = 0.5 * np.sqrt(np.pi)

        uniq1 = np.unique(index)
        uniq2 = np.unique(index2)
        pos1 = {int(d): np.where(index == d)[0] for d in uniq1}
        pos2 = {int(d): np.where(index2 == d)[0] for d in uniq2}

        for d1 in uniq1:
            d1 = int(d1)
            i1 = pos1[d1]
            t1 = t1_all[i1]
            D1 = float(D_vals[d1])
            for d2 in uniq2:
                d2 = int(d2)
                i2 = pos2[d2]
                t2 = t2_all[i2]
                D2 = float(D_vals[d2])
                G = dL_dK[np.ix_(i1, i2)]
                for q in range(self.rank):
                    lq = float(lq_vals[q])
                    c = half_sqrt_pi * lq
                    w1 = float(W_vals[d1, q])
                    w2 = float(W_vals[d2, q])
                    h12, _, _, dh12_dD1, dh12_dD2, dh12_dl = _sim_h(
                        t1[:, None], t2[None, :], D1, D2, lq, need_grad=True
                    )
                    h21, _, _, dh21_dD2, dh21_dD1, dh21_dl = _sim_h(
                        t2[:, None], t1[None, :], D2, D1, lq, need_grad=True
                    )
                    H = h12 + h21.T
                    s_GH = float(np.sum(G * H))
                    self.W.gradient[d1, q] += w2 * c * s_GH
                    self.W.gradient[d2, q] += w1 * c * s_GH
                    pref = w1 * w2
                    if pref != 0.0:
                        dH_dl = dh12_dl + dh21_dl.T
                        dH_dD1 = dh12_dD1 + dh21_dD1.T
                        dH_dD2 = dh12_dD2 + dh21_dD2.T
                        self.lengthscale.gradient[q] += pref * (half_sqrt_pi * s_GH + c * float(np.sum(G * dH_dl)))
                        self.decay.gradient[d1] += pref * c * float(np.sum(G * dH_dD1))
                        self.decay.gradient[d2] += pref * c * float(np.sum(G * dH_dD2))

    def _accumulate_kfu_gradients(self, dL_dK, X_out, idx_out, X_lat, idx_lat):
        """Accumulate gradients from a K_fu(X_out, X_lat) block."""
        glq, gSdq, gB = self._gkfu(X_out, idx_out, X_lat, idx_lat)
        tmp = dL_dK * glq
        for q in np.unique(idx_lat):
            ind = np.where(idx_lat == q)[0]
            self.lengthscale.gradient[q] += tmp[:, ind].sum()
        tmpB = dL_dK * gB
        tmpW = dL_dK * gSdq
        for d in np.unique(idx_out):
            ind = np.where(idx_out == d)[0]
            self.decay.gradient[d] += tmpB[ind, :].sum()
            for q in np.unique(idx_lat):
                ind2 = np.where(idx_lat == q)[0]
                self.W.gradient[d, q] += tmpW[np.ix_(ind, ind2)].sum()

    def _accumulate_kuu_gradients(self, dL_dK, X_lat, idx_lat, X_lat2=None, idx_lat2=None):
        """Accumulate lengthscale gradients from a latent-latent K_uu / K_usu block."""
        if X_lat2 is None:
            tmp = dL_dK * self._gkuu_lq(X_lat, idx_lat)
            for q in np.unique(idx_lat):
                ind = np.where(idx_lat == q)[0]
                self.lengthscale.gradient[q] += tmp[np.ix_(ind, ind)].sum()
        else:
            t1 = X_lat[:, 0:1]
            t2 = X_lat2[:, 0:1]
            lq = self.lengthscale.values
            for q in np.unique(idx_lat):
                ind1 = np.where(idx_lat == q)[0]
                ind2 = np.where(idx_lat2 == q)[0]
                if ind2.size == 0:
                    continue
                diff2 = (t1[ind1] - t2[ind2].T) ** 2
                inv_l2 = 1.0 / (lq[q] * lq[q])
                g_lq = (2.0 * diff2 * inv_l2 / lq[q]) * np.exp(-diff2 * inv_l2)
                self.lengthscale.gradient[q] += float(np.sum(dL_dK[np.ix_(ind1, ind2)] * g_lq))

    def update_gradients_full(self, dL_dK, X, X2=None):
        if hasattr(X, "values"):
            X = X.values
        self.decay.gradient = np.zeros(self.decay.shape)
        self.W.gradient = np.zeros(self.W.shape)
        self.lengthscale.gradient = np.zeros(self.lengthscale.shape)
        index = np.int_(np.round(X[:, 1])).reshape(-1)
        is_lat1 = index >= self.output_dim

        if X2 is None:
            if np.all(is_lat1):
                self._accumulate_kuu_gradients(dL_dK, X, index - self.output_dim)
                return
            if not np.any(is_lat1):
                self._accumulate_kff_gradients(dL_dK, X, index, X, index)
                return
            X2 = X
            index2 = index
            is_lat2 = is_lat1
            same_X = True
        else:
            if hasattr(X2, "values"):
                X2 = X2.values
            index2 = np.int_(np.round(X2[:, 1])).reshape(-1)
            is_lat2 = index2 >= self.output_dim
            same_X = False

        out1, lat1 = np.where(~is_lat1)[0], np.where(is_lat1)[0]
        out2, lat2 = np.where(~is_lat2)[0], np.where(is_lat2)[0]
        if out1.size and out2.size:
            self._accumulate_kff_gradients(dL_dK[np.ix_(out1, out2)], X[out1], index[out1], X2[out2], index2[out2])
        if out1.size and lat2.size:
            self._accumulate_kfu_gradients(
                dL_dK[np.ix_(out1, lat2)], X[out1], index[out1], X2[lat2], index2[lat2] - self.output_dim
            )
        if lat1.size and out2.size:
            self._accumulate_kfu_gradients(
                dL_dK[np.ix_(lat1, out2)].T, X2[out2], index2[out2], X[lat1], index[lat1] - self.output_dim
            )
        if lat1.size and lat2.size:
            if same_X:
                self._accumulate_kuu_gradients(dL_dK[np.ix_(lat1, lat1)], X[lat1], index[lat1] - self.output_dim)
            else:
                self._accumulate_kuu_gradients(
                    dL_dK[np.ix_(lat1, lat2)],
                    X[lat1],
                    index[lat1] - self.output_dim,
                    X2[lat2],
                    index2[lat2] - self.output_dim,
                )

    def update_gradients_diag(self, dL_dKdiag, X):
        if hasattr(X, "values"):
            X = X.values
        self.decay.gradient = np.zeros(self.decay.shape)
        self.W.gradient = np.zeros(self.W.shape)
        self.lengthscale.gradient = np.zeros(self.lengthscale.shape)
        index = np.int_(np.round(X[:, 1])).reshape(-1)
        out_i = np.where(index < self.output_dim)[0]
        if out_i.size == 0:
            return
        X_out = X[out_i]
        idx_out = index[out_i]
        glq, gS, gB = self._gkdiag(X_out, idx_out)
        dL_out = np.asarray(dL_dKdiag).reshape(-1)[out_i, None]
        self.lengthscale.gradient = (dL_out * glq).sum(0)
        tmpB = dL_out * gB
        tmpW = dL_out * gS
        for d in np.unique(idx_out):
            ind = np.where(idx_out == d)[0]
            self.decay.gradient[d] = tmpB[ind, :].sum()
            self.W.gradient[d, :] = tmpW[ind].sum(0)

    def _kff_dt1(self, t1, d1, t2, d2):
        """Derivative dK_ff((t1, d1), (t2, d2)) / dt1 of shape (len(t1), len(t2))."""
        D1 = float(self.decay.values[d1])
        D2 = float(self.decay.values[d2])
        W_vals = self.W.values
        lq_vals = self.lengthscale.values
        half_sqrt_pi = 0.5 * np.sqrt(np.pi)
        out = np.zeros((t1.size, t2.size), dtype=float)
        for q in range(self.rank):
            w12 = float(W_vals[d1, q]) * float(W_vals[d2, q])
            if w12 == 0.0:
                continue
            lq = float(lq_vals[q])
            _, dh12_dt1, _, _, _, _ = _sim_h(t1[:, None], t2[None, :], D1, D2, lq, need_grad=True)
            _, _, dh21_dt1, _, _, _ = _sim_h(t2[:, None], t1[None, :], D2, D1, lq, need_grad=True)
            out += (w12 * half_sqrt_pi * lq) * (dh12_dt1 + dh21_dt1.T)
        return out

    def gradients_X(self, dL_dK, X, X2=None):
        if hasattr(X, "values"):
            X = X.values
        index = np.int_(np.round(X[:, 1])).reshape(-1)
        is_lat1 = index >= self.output_dim
        gX = np.zeros(X.shape)

        if X2 is None:
            if np.all(is_lat1):
                gX[:, 0] = 2.0 * (dL_dK * self._gkuu_X(X, index - self.output_dim)).sum(0)
                return gX
            if not np.any(is_lat1):
                t_all = X[:, 0]
                uniq = np.unique(index)
                pos = {int(d): np.where(index == d)[0] for d in uniq}
                G_sym = dL_dK + dL_dK.T
                for d1 in uniq:
                    d1 = int(d1)
                    i1 = pos[d1]
                    for d2 in uniq:
                        d2 = int(d2)
                        i2 = pos[d2]
                        dK_dt1 = self._kff_dt1(t_all[i1], d1, t_all[i2], d2)
                        gX[i1, 0] += (G_sym[np.ix_(i1, i2)] * dK_dt1).sum(axis=1)
                return gX
            raise NotImplementedError("gradients_X for mixed output/latent X with X2=None is not implemented")
        else:
            if hasattr(X2, "values"):
                X2 = X2.values
            index2 = np.int_(np.round(X2[:, 1])).reshape(-1)
            is_lat2 = index2 >= self.output_dim
            if np.all(is_lat1) and not np.any(is_lat2):  # gradient of Kuf(Z, X) wrt Z
                gX[:, 0] = (dL_dK * self._gkfu_z(X2, index2, X, index - self.output_dim).T).sum(1)
                return gX
            if not np.any(is_lat1) and not np.any(is_lat2):  # gradient of Kff(X, X2) wrt X
                t1_all = X[:, 0]
                t2_all = X2[:, 0]
                uniq1 = np.unique(index)
                uniq2 = np.unique(index2)
                pos1 = {int(d): np.where(index == d)[0] for d in uniq1}
                pos2 = {int(d): np.where(index2 == d)[0] for d in uniq2}
                for d1 in uniq1:
                    d1 = int(d1)
                    i1 = pos1[d1]
                    for d2 in uniq2:
                        d2 = int(d2)
                        i2 = pos2[d2]
                        dK_dt1 = self._kff_dt1(t1_all[i1], d1, t2_all[i2], d2)
                        gX[i1, 0] += (dL_dK[np.ix_(i1, i2)] * dK_dt1).sum(axis=1)
                return gX
            raise NotImplementedError

    # ---------------------------------------#
    #             Helper functions          #
    # ---------------------------------------#

    # Evaluation of squared exponential for LFM
    def _Kuu(self, X, index):
        index = index.reshape(
            index.size,
        )
        t = X[:, 0].reshape(
            X.shape[0],
        )
        lq = self.lengthscale.values.reshape(
            self.rank,
        )
        lq2 = lq * lq
        # Covariance matrix initialization
        kuu = np.zeros((t.size, t.size))
        # Assign 1. to diagonal terms
        kuu[np.diag_indices(t.size)] = 1.0
        # Upper triangular indices
        indtri1, indtri2 = np.triu_indices(t.size, 1)
        # Block Diagonal indices among Upper Triangular indices
        ind = np.where(index[indtri1] == index[indtri2])
        indr = indtri1[ind]
        indc = indtri2[ind]
        r = t[indr] - t[indc]
        r2 = r * r
        # Calculation of  covariance function
        kuu[indr, indc] = np.exp(-r2 / lq2[index[indr]])
        # Completion of lower triangular part
        kuu[indc, indr] = kuu[indr, indc]
        return kuu

    def _Kusu(self, X, index, X2, index2):
        index = index.reshape(
            index.size,
        )
        index2 = index2.reshape(
            index2.size,
        )
        t = X[:, 0].reshape(X.shape[0], 1)
        t2 = X2[:, 0].reshape(1, X2.shape[0])
        lq = self.lengthscale.values.reshape(
            self.rank,
        )
        # Covariance matrix initialization
        kuu = np.zeros((t.size, t2.size))
        for q in range(self.rank):
            ind1 = index == q
            ind2 = index2 == q
            r = t[ind1] / lq[q] - t2[0, ind2] / lq[q]
            r2 = r * r
            # Calculation of  covariance function
            kuu[np.ix_(ind1, ind2)] = np.exp(-r2)
        return kuu

    # Evaluation of cross-covariance function
    def _Kfu(self, X, index, X2, index2):
        # terms that move along t
        t = X[:, 0].reshape(X.shape[0], 1)
        d = np.unique(index)  # Output Indexes
        B = self.decay.values[d]
        S = self.W.values[d, :]
        # Index transformation
        indd = np.arange(self.output_dim)
        indd[d] = np.arange(d.size)
        index = indd[index]
        # Output related variables must be column-wise
        B = B.reshape(B.size, 1)
        # Input related variables must be row-wise
        z = X2[:, 0].reshape(1, X2.shape[0])
        lq = self.lengthscale.values.reshape((1, self.rank))

        kfu = np.empty((t.size, z.size))

        # DxQ terms
        c0 = S * ((0.5 * np.sqrt(np.pi)) * lq)
        nu = B * (0.5 * lq)
        nu2 = nu**2
        # 1xM terms
        z_lq = z / lq[0, index2]
        # NxM terms
        tz = t - z
        tz_lq = tz / lq[0, index2]

        # Upsilon Calculations
        fullind = np.ix_(index, index2)

        upsi = np.exp(nu2[fullind] - B[index] * tz + lnDifErf(-tz_lq + nu[fullind], z_lq + nu[fullind]))
        upsi[t[:, 0] == 0, :] = 0.0
        # Covariance calculation
        kfu = c0[fullind] * upsi

        return kfu

    # Gradient of Kuu wrt lengthscale
    def _gkuu_lq(self, X, index):
        t = X[:, 0].reshape(
            X.shape[0],
        )
        index = index.reshape(
            X.shape[0],
        )
        lq = self.lengthscale.values.reshape(
            self.rank,
        )
        lq2 = lq * lq
        # Covariance matrix initialization
        glq = np.zeros((t.size, t.size))
        # Upper triangular indices
        indtri1, indtri2 = np.triu_indices(t.size, 1)
        # Block Diagonal indices among Upper Triangular indices
        ind = np.where(index[indtri1] == index[indtri2])
        indr = indtri1[ind]
        indc = indtri2[ind]
        r = t[indr] - t[indc]
        r2 = r * r
        r2_lq2 = r2 / lq2[index[indr]]
        # Calculation of  covariance function
        er2_lq2 = np.exp(-r2_lq2)
        # Gradient wrt lq
        c = 2.0 * r2_lq2 / lq[index[indr]]
        glq[indr, indc] = er2_lq2 * c
        # Complete the lower triangular
        glq[indc, indr] = glq[indr, indc]
        return glq

    # Be careful this derivative should be transpose it
    def _gkuu_X(self, X, index):  # Diagonal terms are always zero
        t = X[:, 0].reshape(
            X.shape[0],
        )
        index = index.reshape(
            index.size,
        )
        lq = self.lengthscale.values.reshape(
            self.rank,
        )
        lq2 = lq * lq
        # Covariance matrix initialization
        gt = np.zeros((t.size, t.size))
        # Upper triangular indices
        indtri1, indtri2 = np.triu_indices(t.size, 1)  # Offset of 1 from the diagonal
        # Block Diagonal indices among Upper Triangular indices
        ind = np.where(index[indtri1] == index[indtri2])
        indr = indtri1[ind]
        indc = indtri2[ind]
        r = t[indr] - t[indc]
        r2 = r * r
        r2_lq2 = r2 / (-lq2[index[indr]])
        # Calculation of  covariance function
        er2_lq2 = np.exp(r2_lq2)
        # Gradient wrt t
        c = 2.0 * r / lq2[index[indr]]
        gt[indr, indc] = er2_lq2 * c
        # Complete the lower triangular
        gt[indc, indr] = -gt[indr, indc]
        return gt

    # Gradients for Diagonal Kff
    def _gkdiag(self, X, index):
        index = index.reshape(
            index.size,
        )
        # terms that move along t
        d = np.unique(index)
        B = self.decay[d].values
        S = self.W[d, :].values
        # Index transformation
        indd = np.arange(self.output_dim)
        indd[d] = np.arange(d.size)
        index = indd[index]
        # Output related variables must be column-wise
        t = X[:, 0].reshape(X.shape[0], 1)
        B = B.reshape(B.size, 1)
        S2 = S * S

        # Input related variables must be row-wise
        lq = self.lengthscale.values.reshape(1, self.rank)

        gB = np.empty((t.size,))
        glq = np.empty((t.size, lq.size))
        gS = np.empty((t.size, lq.size))

        # Dx1 terms
        c0 = S2 * lq * np.sqrt(np.pi)

        # DxQ terms
        nu = (0.5 * lq) * B
        nu2 = nu * nu

        # Nx1 terms
        gamt = -B[index] * t
        egamt = np.exp(gamt)
        e2gamt = egamt * egamt

        # NxQ terms
        t_lq = t / lq
        t2_lq2 = -t_lq * t_lq

        etlq2gamt = np.exp(t2_lq2 + gamt)  # NXQ

        ##Upsilon calculations
        # erfnu = erf(nu) #TODO: This can be improved

        upm = np.exp(nu2[index, :] + lnDifErf(nu[index, :], t_lq + nu[index, :]))
        upm[t[:, 0] == 0, :] = 0.0

        upv = np.exp(nu2[index, :] + 2.0 * gamt + lnDifErf(-t_lq + nu[index, :], nu[index, :]))  # egamt*upv
        upv[t[:, 0] == 0, :] = 0.0

        # Gradient wrt S
        c0_S = (S / B) * (lq * np.sqrt(np.pi))

        gS = c0_S[index] * (upm - upv)

        # For B
        CB1 = (0.5 * lq) ** 2 - 0.5 / B**2  # DXQ
        lq2_2B = (0.5 * lq**2) * (S2 / B)  # DXQ
        CB2 = 2.0 * etlq2gamt - e2gamt - 1.0  # NxQ

        # gradient wrt B NxZ
        gB = c0[index, :] * (CB1[index, :] * upm - (CB1[index, :] - t / B[index]) * upv) + lq2_2B[index, :] * CB2

        # Gradient wrt lengthscale
        # DxQ terms
        c0 = (0.5 * np.sqrt(np.pi)) * (S2 / B) * (1.0 + 0.5 * (lq * B) ** 2)
        Clq1 = S2 * (lq * 0.5)
        glq = c0[index] * (upm - upv) + Clq1[index] * CB2

        return glq, gS, gB

    def _gkfu(self, X, index, Z, index2):
        index = index.reshape(
            index.size,
        )
        # TODO: reduce memory usage
        # terms that move along t
        d = np.unique(index)
        B = self.decay[d].values
        S = self.W[d, :].values

        # Index transformation
        indd = np.arange(self.output_dim)
        indd[d] = np.arange(d.size)
        index = indd[index]
        # t column
        t = X[:, 0].reshape(X.shape[0], 1)
        B = B.reshape(B.size, 1)
        # z row
        z = Z[:, 0].reshape(1, Z.shape[0])
        index2 = index2.reshape(
            index2.size,
        )
        lq = self.lengthscale.values.reshape((1, self.rank))

        # kfu = np.empty((t.size, z.size))
        glq = np.empty((t.size, z.size))
        gSdq = np.empty((t.size, z.size))
        gB = np.empty((t.size, z.size))

        # Dx1 terms
        B_2 = B * 0.5
        S_pi = S * (0.5 * np.sqrt(np.pi))
        # DxQ terms
        c0 = S_pi * lq  # lq*Sdq*sqrt(pi)
        nu = B * lq * 0.5
        nu2 = nu * nu

        # 1xM terms
        z_lq = z / lq[0, index2]

        # NxM terms
        tz = t - z
        tz_lq = tz / lq[0, index2]
        etz_lq2 = -np.exp(-tz_lq * tz_lq)
        ez_lq_Bt = np.exp(-z_lq * z_lq - B[index] * t)

        # Upsilon calculations
        fullind = np.ix_(index, index2)
        upsi = np.exp(nu2[fullind] - B[index] * tz + lnDifErf(-tz_lq + nu[fullind], z_lq + nu[fullind]))
        upsi[t[:, 0] == 0.0, :] = 0.0

        # Gradient wrt S
        # DxQ term
        Sa1 = lq * (0.5 * np.sqrt(np.pi))

        gSdq = Sa1[0, index2] * upsi

        # Gradient wrt lq
        la1 = S_pi * (1.0 + 2.0 * nu2)
        Slq = S * lq
        uplq = etz_lq2 * (tz_lq / lq[0, index2] + B_2[index])
        uplq += ez_lq_Bt * (-z_lq / lq[0, index2] + B_2[index])

        glq = la1[fullind] * upsi
        glq += Slq[fullind] * uplq

        # Gradient wrt B
        Slq = Slq * lq
        nulq = nu * lq
        upBd = etz_lq2 + ez_lq_Bt
        gB = c0[fullind] * (nulq[fullind] - tz) * upsi + 0.5 * Slq[fullind] * upBd

        return glq, gSdq, gB

    # TODO: reduce memory usage
    def _gkfu_z(self, X, index, Z, index2):  # Kfu(t,z)
        index = index.reshape(
            index.size,
        )
        # terms that move along t
        d = np.unique(index)
        B = self.decay[d].values
        S = self.W[d, :].values
        # Index transformation
        indd = np.arange(self.output_dim)
        indd[d] = np.arange(d.size)
        index = indd[index]

        # t column
        t = X[:, 0].reshape(X.shape[0], 1)
        B = B.reshape(B.size, 1)
        # z row
        z = Z[:, 0].reshape(1, Z.shape[0])
        index2 = index2.reshape(
            index2.size,
        )
        lq = self.lengthscale.values.reshape((1, self.rank))

        # kfu = np.empty((t.size, z.size))
        gz = np.empty((t.size, z.size))

        # Dx1 terms
        S_pi = S * (0.5 * np.sqrt(np.pi))
        # DxQ terms
        # Slq = S*lq
        c0 = S_pi * lq  # lq*Sdq*sqrt(pi)
        nu = (0.5 * lq) * B
        nu2 = nu * nu

        # 1xM terms
        z_lq = z / lq[0, index2]
        z_lq2 = -z_lq * z_lq
        # NxQ terms
        t_lq = t / lq
        # NxM terms
        zt_lq = z_lq - t_lq[:, index2]
        zt_lq2 = -zt_lq * zt_lq

        # Upsilon calculations
        fullind = np.ix_(index, index2)
        z2 = z_lq + nu[fullind]
        z1 = z2 - t_lq[:, index2]
        upsi = np.exp(nu2[fullind] - B[index] * (t - z) + lnDifErf(z1, z2))
        upsi[t[:, 0] == 0.0, :] = 0.0

        # Gradient wrt z
        za1 = c0 * B
        # za2 = S_w
        gz = za1[fullind] * upsi + S[fullind] * (np.exp(z_lq2 - B[index] * t) - np.exp(zt_lq2))

        return gz


def lnDifErf(z1, z2):
    """
    Compute log of difference of two erfs in a numerically stable manner.
    Based on MATLAB implementation by Antti Honkela and David Luengo.

    Args:
        z1: First argument (scalar or array)
        z2: Second argument (scalar or array)

    Returns:
        log(abs(erf(z1) - erf(z2)))
    """
    is_scalar = np.ndim(z1) == 0 and np.ndim(z2) == 0
    z1_arr, z2_arr = np.broadcast_arrays(np.asarray(z1, dtype=float), np.asarray(z2, dtype=float))

    if is_scalar:
        x1 = float(z1_arr)
        x2 = float(z2_arr)
        if x1 == x2:
            return -np.inf
        if x1 * x2 > 0:
            # Same sign: |erf(x1) - erf(x2)| = erf(b) - erf(a), with 0 < a < b.
            a = min(abs(x1), abs(x2))
            b = max(abs(x1), abs(x2))
            if a >= 0.5:
                # erf(b) - erf(a) = exp(-a^2) * (erfcx(a) - erfcx(b) * exp(a^2 - b^2));
                # a < b ensures a^2 - b^2 < 0 (no overflow) and diff > 0.
                diff = erfcx(a) - erfcx(b) * np.exp(a * a - b * b)
                return float(np.log(np.maximum(diff, 1e-300)) - a * a)
            diff = erf(b) - erf(a)
            return float(np.log(np.maximum(diff, 1e-300)))
        diff = np.abs(erf(x1) - erf(x2))
        return float(np.log(np.maximum(diff, 1e-300)))

    logdiferf = np.empty(z1_arr.shape, dtype=float)

    # Case 1: z1 == z2
    same = z1_arr == z2_arr
    if np.any(same):
        logdiferf[same] = -np.inf

    # Case 2: Both arguments strictly same sign (both > 0 or both < 0)
    same_sign = (z1_arr * z2_arr > 0) & ~same
    if np.any(same_sign):
        abs1 = np.abs(z1_arr[same_sign])
        abs2 = np.abs(z2_arr[same_sign])
        a = np.minimum(abs1, abs2)
        b = np.maximum(abs1, abs2)
        res = np.empty_like(a)
        large = a >= 0.5
        if np.any(large):
            a_l = a[large]
            b_l = b[large]
            diff = erfcx(a_l) - erfcx(b_l) * np.exp(a_l * a_l - b_l * b_l)
            res[large] = np.log(np.maximum(diff, 1e-300)) - a_l * a_l
        if np.any(~large):
            diff = erf(b[~large]) - erf(a[~large])
            res[~large] = np.log(np.maximum(diff, 1e-300))
        logdiferf[same_sign] = res

    # Case 3: Opposite signs or one argument is zero
    other = ~same & ~same_sign
    if np.any(other):
        diff = np.abs(erf(z1_arr[other]) - erf(z2_arr[other]))
        logdiferf[other] = np.log(np.maximum(diff, 1e-300))

    return logdiferf


def _sim_exp_lndiferf(log_pref, z1, z2):
    """Compute exp(log_pref) * (erf(z1) - erf(z2)) stably for array inputs."""
    sgn = np.sign(z1 - z2)
    ld = lnDifErf(z1, z2)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        val = sgn * np.exp(log_pref + ld)
    return np.where(sgn == 0.0, 0.0, val)


def _sim_upsilon1(t, z, D, lq, need_grad=False):
    """Real SIM Upsilon_1(t, z; D, lq) = exp(nu^2 - D(t-z)) * (erf(z/lq + nu) - erf((z-t)/lq + nu)).

    Zero at t = 0. When ``need_grad=True``, returns
    ``(ups, dups_dt, dups_dz, dups_dD, dups_dl)``.
    """
    t_arr, z_arr = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(z, dtype=float))
    nu = 0.5 * D * lq
    z1 = z_arr / lq + nu
    z2 = (z_arr - t_arr) / lq + nu
    log_pref = nu * nu - D * (t_arr - z_arr)
    ups = _sim_exp_lndiferf(log_pref, z1, z2)
    if not need_grad:
        return ups

    inv_sqrt_pi = 1.0 / np.sqrt(np.pi)
    E0 = np.exp(-((z_arr / lq) ** 2) - D * t_arr)
    Et = np.exp(-(((t_arr - z_arr) / lq) ** 2))
    dups_dt = -D * ups + (2.0 * inv_sqrt_pi / lq) * Et
    dups_dz = D * ups + (2.0 * inv_sqrt_pi / lq) * (E0 - Et)
    dups_dD = (0.5 * D * lq * lq - (t_arr - z_arr)) * ups + (lq * inv_sqrt_pi) * (E0 - Et)
    dups_dl = (0.5 * D * D * lq) * ups + (2.0 * inv_sqrt_pi) * (
        (0.5 * D - z_arr / (lq * lq)) * E0 + ((z_arr - t_arr) / (lq * lq) - 0.5 * D) * Et
    )
    return ups, dups_dt, dups_dz, dups_dD, dups_dl


def _sim_h(t1, t2, D1, D2, lq, need_grad=False):
    """Compute h(t1, t2; D1, D2, lq) = (Upsilon_1(t1, t2; D1, lq) - exp(-D2*t2) * Upsilon_1(t1, 0; D1, lq)) / (D1 + D2).

    When ``need_grad=True``, returns ``(h, dh_dt1, dh_dt2, dh_dD1, dh_dD2, dh_dl)``.
    """
    t1_arr, t2_arr = np.broadcast_arrays(np.asarray(t1, dtype=float), np.asarray(t2, dtype=float))
    inv_sum = 1.0 / (D1 + D2)
    e2 = np.exp(-D2 * t2_arr)

    if not need_grad:
        u1 = _sim_upsilon1(t1_arr, t2_arr, D1, lq)
        u0 = _sim_upsilon1(t1_arr, 0.0, D1, lq)
        return (u1 - e2 * u0) * inv_sum

    u1, du1_dt1, du1_dt2, du1_dD1, du1_dl = _sim_upsilon1(t1_arr, t2_arr, D1, lq, need_grad=True)
    u0, du0_dt1, _, du0_dD1, du0_dl = _sim_upsilon1(t1_arr, 0.0, D1, lq, need_grad=True)
    h = (u1 - e2 * u0) * inv_sum
    dh_dt1 = (du1_dt1 - e2 * du0_dt1) * inv_sum
    dh_dt2 = (du1_dt2 + D2 * e2 * u0) * inv_sum
    dh_dD1 = (du1_dD1 - e2 * du0_dD1) * inv_sum - h * inv_sum
    dh_dD2 = (t2_arr * e2 * u0) * inv_sum - h * inv_sum
    dh_dl = (du1_dl - e2 * du0_dl) * inv_sum
    return h, dh_dt1, dh_dt2, dh_dD1, dh_dD2, dh_dl
