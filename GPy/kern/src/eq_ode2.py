# Copyright (c) 2014, Cristian Guarnizo.
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np
from ...util.rng import as_rng
from ...util.gaussian_special import wofz
from .kern import Kern
from ...core.parameterization import Param
from GPy.core.parameterization.transformations import Logexp
from GPy.core.parameterization.caching import Cache_this


class EQ_ODE2(Kern):
    """
    Latent Force Model (LFM) kernel for second-order differential equations (Driven Input Single Input Motif - DISIM).

    This kernel implements the covariance function for second-order differential equations driven by
    an exponentiated quadratic (RBF) covariance, which extends the LFM framework to second-order systems.

    The outputs of this kernel have the form:
    .. math::
       \\frac{\\text{d}^2y_j(t)}{\\text{d}^2t} + C_j\\frac{\\text{d}y_j(t)}{\\text{d}t} + B_jy_j(t) = \\sum_{i=1}^R w_{j,i} u_i(t)

    where :math:`R` is the rank of the system, :math:`w_{j,i}` is the sensitivity of the :math:`j`th output
    to the :math:`i`th latent function, :math:`C_j` is the damping coefficient, :math:`B_j` is the spring constant,
    and :math:`u_i(t)` are independent latent Gaussian processes governed by an exponentiated quadratic covariance.

    This kernel is equivalent to the LFM kernel from the GPmat toolbox and
    implements the mathematical framework described in:


    - Álvarez et al. (2009): "Latent Force Models"
    - Álvarez et al. (2013): "Linear Latent Force Models Using Gaussian Processes"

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
    :param C: Damping coefficients for the second order system (array of length output_dim)
    :type C: array
    :param B: Spring constants for the second order system (array of length output_dim)
    :type B: array
    :param active_dims: Active dimensions for the kernel
    :type active_dims: array
    :param name: Name of the kernel
    :type name: str

    .. Note: This kernel requires input_dim=2 where the first dimension is time and the second is the output index.
    """

    # This code will only work for the sparseGP model, due to limitations in models for this kernel
    def __init__(
        self,
        input_dim=2,
        output_dim=1,
        rank=1,
        W=None,
        lengthscale=None,
        C=None,
        B=None,
        active_dims=None,
        name="eq_ode2",
        rng=None,
    ):
        rng_gen = as_rng(rng)
        # input_dim should be 1, but kern._slice_X is not returning index information required to evaluate kernels
        assert input_dim == 2, "only defined for 1 input dims"
        super(EQ_ODE2, self).__init__(input_dim=input_dim, active_dims=active_dims, name=name)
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
            # W = 0.5*np.random.randn(self.output_dim, self.rank)/np.sqrt(self.rank)
            W = np.ones((self.output_dim, self.rank))
        else:
            assert W.shape == (self.output_dim, self.rank)

        if C is None:
            C = np.ones(self.output_dim)

        if B is None:
            B = np.ones(self.output_dim)

        self.C = Param("C", C, Logexp())
        self.B = Param("B", B, Logexp())
        self.lengthscale = Param("lengthscale", lengthscale, Logexp())
        self.W = Param("W", W)
        self.link_parameters(self.lengthscale, self.C, self.B, self.W)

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
            K = np.zeros((X.shape[0], X.shape[0]), dtype=float)
            out1 = np.where(~is_lat1)[0]
            lat1 = np.where(is_lat1)[0]
            K[np.ix_(out1, out1)] = self._Kff(X[out1], index[out1])
            K[np.ix_(lat1, lat1)] = self._Kuu(X[lat1], index[lat1] - self.output_dim)
            Kfu = self._Kfu(X[out1], index[out1], X[lat1], index[lat1] - self.output_dim)
            K[np.ix_(out1, lat1)] = Kfu
            K[np.ix_(lat1, out1)] = Kfu.T
            return K

        if hasattr(X2, "values"):
            X2 = X2.values
        index2 = np.int_(np.round(X2[:, 1])).reshape(-1)
        is_lat2 = index2 >= self.output_dim

        if not np.any(is_lat1) and not np.any(is_lat2):
            return self._Kff(X, index, X2, index2)
        if not np.any(is_lat1) and np.all(is_lat2):
            return self._Kfu(X, index, X2, index2 - self.output_dim)
        if np.all(is_lat1) and not np.any(is_lat2):
            return self._Kfu(X2, index2, X, index - self.output_dim).T
        if np.all(is_lat1) and np.all(is_lat2):
            return self._Kusu(X, index - self.output_dim, X2, index2 - self.output_dim)

        K = np.zeros((X.shape[0], X2.shape[0]), dtype=float)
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
            return np.ones(X.shape[0])
        if not np.any(is_lat):
            return np.sum(self._Kdiag(X), axis=1)
        kdiag = np.ones(X.shape[0], dtype=float)
        out_i = np.where(~is_lat)[0]
        kdiag[out_i] = np.sum(self._Kdiag(X[out_i]), axis=1)
        return kdiag

    # Calculate the covariance function for diag(Kff(X,X))
    _CRITICAL_RTOL = 1e-4
    _CRITICAL_DELTA = 2e-3

    def _critical_interp(self, method, index, *args):
        """
        Evaluate ``method(*args, _B_override=...)`` via 4-point symmetric
        Lagrange interpolation in ``B`` around ``B_0 = C^2 / 4`` when any
        output is at or near critical damping (``|4 B - C^2| <= rtol * max(4 B, C^2)``),
        where the underdamped/overdamped formulas divide by ``w = 0``.
        """
        B_orig = self.B.values
        C_orig = self.C.values
        d_unique = np.unique(index)
        B_d = B_orig[d_unique]
        C2_d = C_orig[d_unique] ** 2
        scale = np.maximum(np.maximum(4.0 * B_d, C2_d), 1e-30)
        crit_d = d_unique[np.abs(4.0 * B_d - C2_d) <= self._CRITICAL_RTOL * scale]
        if crit_d.size == 0:
            return None

        B0 = 0.25 * C_orig[crit_d] ** 2
        delta = self._CRITICAL_DELTA * np.maximum(B0, 1e-12)
        u = (B_orig[crit_d] - B0) / delta
        weights_per_d = {
            -2.0: -((u * u - 1.0) * (u - 2.0)) / 12.0,
            -1.0: ((u * u - 4.0) * (u - 1.0)) / 6.0,
            1.0: -((u * u - 4.0) * (u + 1.0)) / 6.0,
            2.0: ((u * u - 1.0) * (u + 2.0)) / 12.0,
        }

        crit_pos = {int(di): pos for pos, di in enumerate(crit_d)}
        acc = None
        for node, w_crit in weights_per_d.items():
            w_row = np.full(index.shape[0], 0.25, dtype=float)
            for di, pos in crit_pos.items():
                w_row[index == di] = w_crit[pos]
            B_pert = B_orig.copy()
            B_pert[crit_d] = B0 + node * delta
            val = method(*args, _B_override=B_pert)
            if isinstance(val, tuple):
                if acc is None:
                    acc = [v * w_row.reshape((-1,) + (1,) * (v.ndim - 1)) for v in val]
                else:
                    for k, v in enumerate(val):
                        acc[k] = acc[k] + v * w_row.reshape((-1,) + (1,) * (v.ndim - 1))
            else:
                w_bc = w_row.reshape((-1,) + (1,) * (val.ndim - 1))
                acc = val * w_bc if acc is None else acc + val * w_bc
        return tuple(acc) if isinstance(acc, list) else acc

    def _Kdiag(self, X, _B_override=None):
        # This way is not working, indexes are lost after using k._slice_X
        # index = np.asarray(X, dtype=int)
        # index = index.reshape(index.size,)
        if hasattr(X, "values"):
            X = X.values
        index = np.int_(X[:, 1])
        index = index.reshape(
            index.size,
        )
        if _B_override is None:
            interp = self._critical_interp(self._Kdiag, index, X)
            if interp is not None:
                return interp

        # terms that move along t
        t = X[:, 0].reshape(X.shape[0], 1)
        d = np.unique(index)  # Output Indexes
        B = (self.B.values if _B_override is None else _B_override)[d]
        C = self.C.values[d]
        S = self.W.values[d, :]
        # Index transformation
        indd = np.arange(self.output_dim)
        indd[d] = np.arange(d.size)
        index = indd[index]
        # Check where wd becomes complex
        wbool = C * C >= 4.0 * B
        B = B.reshape(B.size, 1)
        C = C.reshape(C.size, 1)
        alpha = 0.5 * C
        C2 = C * C

        wbool2 = wbool[index]
        ind2t = np.where(wbool2)
        ind3t = np.where(np.logical_not(wbool2))

        # Terms that move along q
        lq = self.lengthscale.values.reshape(1, self.lengthscale.size)
        S2 = S * S
        kdiag = np.empty((t.size, lq.size))

        indD = np.arange(B.size)
        # (1) When wd is real
        if np.any(np.logical_not(wbool)):
            # Indexes of index and t related to (2)
            t1 = t[ind3t]
            ind = index[ind3t]
            d = np.asarray(np.where(np.logical_not(wbool))[0])  # Selection of outputs
            indd = indD.copy()
            indd[d] = np.arange(d.size)
            ind = indd[ind]
            # Dx1 terms
            S2lq = S2[d] * (0.5 * lq)
            c0 = S2lq * np.sqrt(np.pi)
            w = 0.5 * np.sqrt(4.0 * B[d] - C2[d])
            alphad = alpha[d]
            w2 = w * w
            gam = alphad + 1j * w
            gamc = alphad - 1j * w
            c1 = 0.5 / (alphad * w2)
            c2 = 0.5 / (gam * w2)
            c = c1 - c2
            # DxQ terms
            nu = lq * (gam * 0.5)
            K01 = c0 * c
            # Nx1 terms
            gamt = -gam[ind] * t1
            gamct = -gamc[ind] * t1
            egamt = np.exp(gamt)
            ec = egamt * c2[ind] - np.exp(gamct) * c1[ind]
            # NxQ terms
            t_lq = t1 / lq

            # Upsilon Calculations
            # Using wofz
            wnu = wofz(1j * nu)
            lwnu = np.log(wnu)
            t2_lq2 = -t_lq * t_lq
            upm = wnu[ind] - np.exp(t2_lq2 + gamt + np.log(wofz(1j * (t_lq + nu[ind]))))
            upm[t1[:, 0] == 0, :] = 0.0

            nu2 = nu * nu
            z1 = nu[ind] - t_lq
            indv1 = np.where(z1.real >= 0.0)
            indv2 = np.where(z1.real < 0.0)
            upv = -np.exp(lwnu[ind] + gamt)
            if len(indv1[0]) > 0:
                upv[indv1] += np.exp(t2_lq2[indv1] + np.log(wofz(1j * z1[indv1])))
            if len(indv2[0]) > 0:
                upv[indv2] += np.exp(nu2[ind[indv2[0]], indv2[1]] + gamt[indv2[0], 0] + np.log(2.0)) - np.exp(
                    t2_lq2[indv2] + np.log(wofz(-1j * z1[indv2]))
                )
            upv[t1[:, 0] == 0, :] = 0.0

            # Covariance calculation
            kdiag[ind3t] = np.real(K01[ind] * upm)
            kdiag[ind3t] += np.real((c0[ind] * ec) * upv)

        # (2) When w_d is complex
        if np.any(wbool):
            t1 = t[ind2t]
            ind = index[ind2t]
            # Index transformation
            d = np.asarray(np.where(wbool)[0])
            indd = indD.copy()
            indd[d] = np.arange(d.size)
            ind = indd[ind]
            # Dx1 terms
            S2lq = S2[d] * (lq * 0.25)
            c0 = S2lq * np.sqrt(np.pi)
            w = 0.5 * np.sqrt(C2[d] - 4.0 * B[d])
            alphad = alpha[d]
            gam = alphad - w
            gamc = alphad + w
            w2 = -w * w
            c1 = 0.5 / (alphad * w2)
            c21 = 0.5 / (gam * w2)
            c22 = 0.5 / (gamc * w2)
            c = c1 - c21
            c2 = c1 - c22
            # DxQ terms
            K011 = c0 * c
            K012 = c0 * c2
            nu = lq * (0.5 * gam)
            nuc = lq * (0.5 * gamc)
            # Nx1 terms
            gamt = -gam[ind] * t1
            gamct = -gamc[ind] * t1
            egamt = np.exp(gamt)
            egamct = np.exp(gamct)
            ec = egamt * c21[ind] - egamct * c1[ind]
            ec2 = egamct * c22[ind] - egamt * c1[ind]
            # NxQ terms
            t_lq = t1 / lq

            # Upsilon Calculations using wofz
            t2_lq2 = -t_lq * t_lq  # Required when using wofz
            wnu = wofz(1j * nu).real
            lwnu = np.log(wnu)
            upm = wnu[ind] - np.exp(t2_lq2 + gamt + np.log(wofz(1j * (t_lq + nu[ind])).real))
            upm[t1[:, 0] == 0.0, :] = 0.0

            nu2 = nu * nu
            z1 = nu[ind] - t_lq
            indv1 = np.where(z1 >= 0.0)
            indv2 = np.where(z1 < 0.0)
            upv = -np.exp(lwnu[ind] + gamt)
            if len(indv1[0]) > 0:
                upv[indv1] += np.exp(t2_lq2[indv1] + np.log(wofz(1j * z1[indv1]).real))
            if len(indv2[0]) > 0:
                upv[indv2] += np.exp(nu2[ind[indv2[0]], indv2[1]] + gamt[indv2[0], 0] + np.log(2.0)) - np.exp(
                    t2_lq2[indv2] + np.log(wofz(-1j * z1[indv2]).real)
                )
            upv[t1[:, 0] == 0, :] = 0.0

            wnuc = wofz(1j * nuc).real
            lwnuc = np.log(wnuc)

            upmc = wnuc[ind] - np.exp(t2_lq2 + gamct + np.log(wofz(1j * (t_lq + nuc[ind])).real))
            upmc[t1[:, 0] == 0.0, :] = 0.0

            nuc2 = nuc * nuc
            z1 = nuc[ind] - t_lq
            indv1 = np.where(z1 >= 0.0)
            indv2 = np.where(z1 < 0.0)
            upvc = -np.exp(lwnuc[ind] + gamct)
            if len(indv1[0]) > 0:
                upvc[indv1] += np.exp(t2_lq2[indv1] + np.log(wofz(1j * z1[indv1]).real))
            if len(indv2[0]) > 0:
                upvc[indv2] += np.exp(nuc2[ind[indv2[0]], indv2[1]] + gamct[indv2[0], 0] + np.log(2.0)) - np.exp(
                    t2_lq2[indv2] + np.log(wofz(-1j * z1[indv2]).real)
                )
            upvc[t1[:, 0] == 0, :] = 0.0

            # Covariance calculation
            kdiag[ind2t] = K011[ind] * upm + K012[ind] * upmc + (c0[ind] * ec) * upv + (c0[ind] * ec2) * upvc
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
        C_vals = self.C.values
        B_vals = self.B.values
        W_vals = self.W.values
        lq_vals = self.lengthscale.values

        uniq1 = np.unique(index)
        uniq2 = uniq1 if sym else np.unique(index2)
        pos1 = {int(d): np.where(index == d)[0] for d in uniq1}
        pos2 = pos1 if sym else {int(d): np.where(index2 == d)[0] for d in uniq2}

        for d1 in uniq1:
            d1 = int(d1)
            i1 = pos1[d1]
            t1 = t1_all[i1]
            C1 = float(C_vals[d1])
            B1 = float(B_vals[d1])
            for d2 in uniq2:
                d2 = int(d2)
                if sym and d2 < d1:
                    continue
                i2 = pos2[d2]
                t2 = t2_all[i2]
                C2 = float(C_vals[d2])
                B2 = float(B_vals[d2])
                block = np.zeros((i1.size, i2.size), dtype=float)
                for q in range(self.rank):
                    w12 = float(W_vals[d1, q]) * float(W_vals[d2, q])
                    if w12 == 0.0:
                        continue
                    lq = float(lq_vals[q])
                    block += w12 * _lfm_kff_pair(t1, t2, C1, B1, C2, B2, lq)
                K[np.ix_(i1, i2)] = block
                if sym and d2 > d1:
                    K[np.ix_(i2, i1)] = block.T
        return K

    def _accumulate_kff_gradients(self, dL_dK, X, index, X2, index2):
        """Accumulate gradients into C, B, W, and lengthscale from an output-output block."""
        t1_all = X[:, 0]
        t2_all = X2[:, 0]
        C_vals = self.C.values
        B_vals = self.B.values
        W_vals = self.W.values
        lq_vals = self.lengthscale.values

        uniq1 = np.unique(index)
        uniq2 = np.unique(index2)
        pos1 = {int(d): np.where(index == d)[0] for d in uniq1}
        pos2 = {int(d): np.where(index2 == d)[0] for d in uniq2}

        for d1 in uniq1:
            d1 = int(d1)
            i1 = pos1[d1]
            t1 = t1_all[i1]
            C1 = float(C_vals[d1])
            B1 = float(B_vals[d1])
            hC1 = min(1e-6, 0.25 * abs(C1)) if C1 != 0.0 else 1e-6
            hB1 = min(1e-6, 0.25 * abs(B1)) if B1 != 0.0 else 1e-6
            for d2 in uniq2:
                d2 = int(d2)
                i2 = pos2[d2]
                t2 = t2_all[i2]
                C2 = float(C_vals[d2])
                B2 = float(B_vals[d2])
                hC2 = min(1e-6, 0.25 * abs(C2)) if C2 != 0.0 else 1e-6
                hB2 = min(1e-6, 0.25 * abs(B2)) if B2 != 0.0 else 1e-6
                G = dL_dK[np.ix_(i1, i2)]
                for q in range(self.rank):
                    lq = float(lq_vals[q])
                    w1 = float(W_vals[d1, q])
                    w2 = float(W_vals[d2, q])
                    P = _lfm_kff_pair(t1, t2, C1, B1, C2, B2, lq)
                    s_GP = float(np.sum(G * P))
                    self.W.gradient[d1, q] += w2 * s_GP
                    self.W.gradient[d2, q] += w1 * s_GP
                    pref = w1 * w2
                    if pref == 0.0:
                        continue
                    hl = min(1e-6, 0.25 * abs(lq)) if lq != 0.0 else 1e-6
                    dP_dl = (
                        _lfm_kff_pair(t1, t2, C1, B1, C2, B2, lq + hl) - _lfm_kff_pair(t1, t2, C1, B1, C2, B2, lq - hl)
                    ) / (2.0 * hl)
                    self.lengthscale.gradient[q] += pref * float(np.sum(G * dP_dl))

                    dP_dC1 = (
                        _lfm_kff_pair(t1, t2, C1 + hC1, B1, C2, B2, lq)
                        - _lfm_kff_pair(t1, t2, C1 - hC1, B1, C2, B2, lq)
                    ) / (2.0 * hC1)
                    dP_dB1 = (
                        _lfm_kff_pair(t1, t2, C1, B1 + hB1, C2, B2, lq)
                        - _lfm_kff_pair(t1, t2, C1, B1 - hB1, C2, B2, lq)
                    ) / (2.0 * hB1)
                    self.C.gradient[d1] += pref * float(np.sum(G * dP_dC1))
                    self.B.gradient[d1] += pref * float(np.sum(G * dP_dB1))

                    dP_dC2 = (
                        _lfm_kff_pair(t1, t2, C1, B1, C2 + hC2, B2, lq)
                        - _lfm_kff_pair(t1, t2, C1, B1, C2 - hC2, B2, lq)
                    ) / (2.0 * hC2)
                    dP_dB2 = (
                        _lfm_kff_pair(t1, t2, C1, B1, C2, B2 + hB2, lq)
                        - _lfm_kff_pair(t1, t2, C1, B1, C2, B2 - hB2, lq)
                    ) / (2.0 * hB2)
                    self.C.gradient[d2] += pref * float(np.sum(G * dP_dC2))
                    self.B.gradient[d2] += pref * float(np.sum(G * dP_dB2))

    def _accumulate_kfu_gradients(self, dL_dK, X_out, idx_out, X_lat, idx_lat):
        """Accumulate gradients from a K_fu(X_out, X_lat) block."""
        glq, gSdq, gB, gC = self._gkfu(X_out, idx_out, X_lat, idx_lat)
        tmp = dL_dK * glq
        for q in np.unique(idx_lat):
            ind = np.where(idx_lat == q)[0]
            self.lengthscale.gradient[q] += tmp[:, ind].sum()
        tmpB = dL_dK * gB
        tmpC = dL_dK * gC
        tmpW = dL_dK * gSdq
        for d in np.unique(idx_out):
            ind = np.where(idx_out == d)[0]
            self.B.gradient[d] += tmpB[ind, :].sum()
            self.C.gradient[d] += tmpC[ind, :].sum()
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
        self.B.gradient = np.zeros(self.B.shape)
        self.C.gradient = np.zeros(self.C.shape)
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
        self.B.gradient = np.zeros(self.B.shape)
        self.C.gradient = np.zeros(self.C.shape)
        self.W.gradient = np.zeros(self.W.shape)
        self.lengthscale.gradient = np.zeros(self.lengthscale.shape)
        index = np.int_(np.round(X[:, 1])).reshape(-1)
        out_i = np.where(index < self.output_dim)[0]
        if out_i.size == 0:
            return
        X_out = X[out_i]
        idx_out = index[out_i]
        glq, gS, gB, gC = self._gkdiag(X_out, idx_out)
        dL_out = np.asarray(dL_dKdiag).reshape(-1)[out_i, None]
        self.lengthscale.gradient = (dL_out * glq).sum(0)
        tmpB = dL_out * gB
        tmpC = dL_out * gC
        tmpW = dL_out * gS
        for d in np.unique(idx_out):
            ind = np.where(idx_out == d)[0]
            self.B.gradient[d] = tmpB[ind, :].sum()
            self.C.gradient[d] = tmpC[ind, :].sum()
            self.W.gradient[d, :] = tmpW[ind].sum(0)

    def _kff_dt1(self, t1, d1, t2, d2):
        """Derivative dK_ff((t1, d1), (t2, d2)) / dt1 of shape (len(t1), len(t2))."""
        C1 = float(self.C.values[d1])
        B1 = float(self.B.values[d1])
        C2 = float(self.C.values[d2])
        B2 = float(self.B.values[d2])
        W_vals = self.W.values
        lq_vals = self.lengthscale.values
        h = 1e-6
        t1_arr = np.asarray(t1, dtype=float)
        t1_plus = t1_arr + h
        t1_minus = np.maximum(t1_arr - h, 0.0)
        denom = (t1_plus - t1_minus)[:, None]
        out = np.zeros((t1_arr.size, len(t2)), dtype=float)
        for q in range(self.rank):
            w12 = float(W_vals[d1, q]) * float(W_vals[d2, q])
            if w12 == 0.0:
                continue
            lq = float(lq_vals[q])
            P_plus = _lfm_kff_pair(t1_plus, t2, C1, B1, C2, B2, lq)
            P_minus = _lfm_kff_pair(t1_minus, t2, C1, B1, C2, B2, lq)
            out += w12 * ((P_plus - P_minus) / denom)
        out[t1_arr == 0.0, :] = 0.0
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
        # Completation of lower triangular part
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
    def _Kfu(self, X, index, X2, index2, _B_override=None):
        if _B_override is None:
            interp = self._critical_interp(self._Kfu, index, X, index, X2, index2)
            if interp is not None:
                return interp
        # terms that move along t
        t = X[:, 0].reshape(X.shape[0], 1)
        d = np.unique(index)  # Output Indexes
        B = (self.B.values if _B_override is None else _B_override)[d]
        C = self.C.values[d]
        S = self.W.values[d, :]
        # Index transformation
        indd = np.arange(self.output_dim)
        indd[d] = np.arange(d.size)
        index = indd[index]
        # Check where wd becomes complex
        wbool = C * C >= 4.0 * B
        # Output related variables must be column-wise
        C = C.reshape(C.size, 1)
        B = B.reshape(B.size, 1)
        C2 = C * C
        # Input related variables must be row-wise
        z = X2[:, 0].reshape(1, X2.shape[0])
        lq = self.lengthscale.values.reshape((1, self.rank))
        # print np.max(z), np.max(z/lq[0, index2])
        alpha = 0.5 * C

        wbool2 = wbool[index]
        ind2t = np.where(wbool2)
        ind3t = np.where(np.logical_not(wbool2))

        kfu = np.empty((t.size, z.size))

        indD = np.arange(B.size)
        # (1) when wd is real
        if np.any(np.logical_not(wbool)):
            # Indexes of index and t related to (2)
            t1 = t[ind3t]
            ind = index[ind3t]
            # Index transformation
            d = np.asarray(np.where(np.logical_not(wbool))[0])
            indd = indD.copy()
            indd[d] = np.arange(d.size)
            ind = indd[ind]
            # Dx1 terms
            w = 0.5 * np.sqrt(4.0 * B[d] - C2[d])
            alphad = alpha[d]
            gam = alphad - 1j * w

            # DxQ terms
            Slq = (S[d] / w) * (0.5 * lq)
            c0 = Slq * np.sqrt(np.pi)
            nu = gam * (0.5 * lq)
            # 1xM terms
            z_lq = z / lq[0, index2]
            # NxQ terms
            t_lq = t1 / lq
            # NxM terms
            zt_lq = z_lq - t_lq[:, index2]

            # Upsilon Calculations
            # Using wofz
            tz = t1 - z
            fullind = np.ix_(ind, index2)
            zt_lq2 = -zt_lq * zt_lq
            z_lq2 = -z_lq * z_lq
            gamt = -gam[ind] * t1

            upsi = -np.exp(z_lq2 + gamt + np.log(wofz(1j * (z_lq + nu[fullind]))))
            z1 = zt_lq + nu[fullind]
            indv1 = np.where(z1.real >= 0.0)
            indv2 = np.where(z1.real < 0.0)
            if len(indv1[0]) > 0:
                upsi[indv1] += np.exp(zt_lq2[indv1] + np.log(wofz(1j * z1[indv1])))
            if len(indv2[0]) > 0:
                nua2 = nu[ind[indv2[0]], index2[indv2[1]]] ** 2
                upsi[indv2] += np.exp(nua2 - gam[ind[indv2[0]], 0] * tz[indv2] + np.log(2.0)) - np.exp(
                    zt_lq2[indv2] + np.log(wofz(-1j * z1[indv2]))
                )
            upsi[t1[:, 0] == 0.0, :] = 0.0

            # Covariance calculation
            kfu[ind3t] = c0[fullind] * upsi.imag

        # (2) when wd is complex
        if np.any(wbool):
            # Indexes of index and t related to (2)
            t1 = t[ind2t]
            ind = index[ind2t]
            # Index transformation
            d = np.asarray(np.where(wbool)[0])
            indd = indD.copy()
            indd[d] = np.arange(d.size)
            ind = indd[ind]
            # Dx1 terms
            w = 0.5 * np.sqrt(C2[d] - 4.0 * B[d])
            alphad = alpha[d]
            gam = alphad - w
            gamc = alphad + w
            # DxQ terms
            Slq = S[d] * (lq * 0.25)
            c0 = -Slq * (np.sqrt(np.pi) / w)
            nu = gam * (lq * 0.5)
            nuc = gamc * (lq * 0.5)
            # 1xM terms
            z_lq = z / lq[0, index2]
            # NxQ terms
            t_lq = t1 / lq[0, index2]
            # NxM terms
            zt_lq = z_lq - t_lq

            # Upsilon Calculations
            tz = t1 - z
            z_lq2 = -z_lq * z_lq
            zt_lq2 = -zt_lq * zt_lq
            gamt = -gam[ind] * t1
            gamct = -gamc[ind] * t1
            fullind = np.ix_(ind, index2)
            upsi = np.exp(z_lq2 + gamt + np.log(wofz(1j * (z_lq + nu[fullind])).real)) - np.exp(
                z_lq2 + gamct + np.log(wofz(1j * (z_lq + nuc[fullind])).real)
            )

            z1 = zt_lq + nu[fullind]
            indv1 = np.where(z1 >= 0.0)
            indv2 = np.where(z1 < 0.0)
            if len(indv1[0]) > 0:
                upsi[indv1] -= np.exp(zt_lq2[indv1] + np.log(wofz(1j * z1[indv1]).real))
            if len(indv2[0]) > 0:
                nua2 = nu[ind[indv2[0]], index2[indv2[1]]] ** 2
                upsi[indv2] -= np.exp(nua2 - gam[ind[indv2[0]], 0] * tz[indv2] + np.log(2.0)) - np.exp(
                    zt_lq2[indv2] + np.log(wofz(-1j * z1[indv2]).real)
                )
            z1 = zt_lq + nuc[fullind]
            indv1 = np.where(z1 >= 0.0)
            indv2 = np.where(z1 < 0.0)
            if len(indv1[0]) > 0:
                upsi[indv1] += np.exp(zt_lq2[indv1] + np.log(wofz(1j * z1[indv1]).real))
            if len(indv2[0]) > 0:
                nuac2 = nuc[ind[indv2[0]], index2[indv2[1]]] ** 2
                upsi[indv2] += np.exp(nuac2 - gamc[ind[indv2[0]], 0] * tz[indv2] + np.log(2.0)) - np.exp(
                    zt_lq2[indv2] + np.log(wofz(-1j * z1[indv2]).real)
                )
            upsi[t1[:, 0] == 0.0, :] = 0.0

            kfu[ind2t] = c0[np.ix_(ind, index2)] * upsi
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
    def _gkdiag(self, X, index, _B_override=None):
        index = index.reshape(
            index.size,
        )
        if _B_override is None:
            interp = self._critical_interp(self._gkdiag, index, X, index)
            if interp is not None:
                return interp
        # terms that move along t
        d = np.unique(index)
        B = (self.B.values if _B_override is None else _B_override)[d]
        C = self.C[d].values
        S = self.W[d, :].values
        # Index transformation
        indd = np.arange(self.output_dim)
        indd[d] = np.arange(d.size)
        index = indd[index]
        # Check where wd becomes complex
        wbool = C * C >= 4.0 * B
        # Output related variables must be column-wise
        t = X[:, 0].reshape(X.shape[0], 1)
        B = B.reshape(B.size, 1)
        C = C.reshape(C.size, 1)
        alpha = 0.5 * C
        C2 = C * C
        S2 = S * S

        wbool2 = wbool[index]
        ind2t = np.where(wbool2)
        ind3t = np.where(np.logical_not(wbool2))

        # Input related variables must be row-wise
        lq = self.lengthscale.values.reshape(1, self.rank)
        lq2 = lq * lq

        gB = np.empty((t.size, lq.size))
        gC = np.empty((t.size, lq.size))
        glq = np.empty((t.size, lq.size))
        gS = np.empty((t.size, lq.size))

        indD = np.arange(B.size)
        # (1) When wd is real
        if np.any(np.logical_not(wbool)):
            # Indexes of index and t related to (1)
            t1 = t[ind3t]
            ind = index[ind3t]
            # Index transformation
            d = np.asarray(np.where(np.logical_not(wbool))[0])
            indd = indD.copy()
            indd[d] = np.arange(d.size)
            ind = indd[ind]
            # Dx1 terms
            S2lq = S2[d] * (0.5 * lq)
            c0 = S2lq * np.sqrt(np.pi)

            w = 0.5 * np.sqrt(4.0 * B[d] - C2[d])
            alphad = alpha[d]
            alpha2 = alphad * alphad
            w2 = w * w
            gam = alphad + 1j * w
            gam2 = gam * gam
            gamc = alphad - 1j * w
            c1 = 0.5 / alphad
            c2 = 0.5 / gam
            c = c1 - c2

            # DxQ terms
            c0 = c0 / w2
            nu = (0.5 * lq) * gam
            # Nx1 terms
            gamt = -gam[ind] * t1
            gamct = -gamc[ind] * t1
            egamt = np.exp(gamt)
            egamct = np.exp(gamct)
            ec = egamt * c2[ind] - egamct * c1[ind]

            # NxQ terms
            t_lq = t1 / lq
            t2_lq2 = -t_lq * t_lq
            t_lq2 = t_lq / lq

            et2_lq2 = np.exp(t2_lq2)
            etlq2gamt = np.exp(t2_lq2 + gamt)

            ##Upsilon calculations
            # Using wofz
            wnu = wofz(1j * nu)
            lwnu = np.log(wnu)
            t2_lq2 = -t_lq * t_lq
            upm = wnu[ind] - np.exp(t2_lq2 + gamt + np.log(wofz(1j * (t_lq + nu[ind]))))
            upm[t1[:, 0] == 0, :] = 0.0

            nu2 = nu * nu
            z1 = nu[ind] - t_lq
            indv1 = np.where(z1.real >= 0.0)
            indv2 = np.where(z1.real < 0.0)
            upv = -np.exp(lwnu[ind] + gamt)
            if len(indv1[0]) > 0:
                upv[indv1] += np.exp(t2_lq2[indv1] + np.log(wofz(1j * z1[indv1])))
            if len(indv2[0]) > 0:
                upv[indv2] += np.exp(nu2[ind[indv2[0]], indv2[1]] + gamt[indv2[0], 0] + np.log(2.0)) - np.exp(
                    t2_lq2[indv2] + np.log(wofz(-1j * z1[indv2]))
                )
            upv[t1[:, 0] == 0, :] = 0.0

            # Gradient wrt S
            Slq = S[d] * lq  # For grad wrt S
            c0_S = Slq * np.sqrt(np.pi) / w2
            K01 = c0_S * c

            gS[ind3t] = np.real(K01[ind] * upm) + np.real((c0_S[ind] * ec) * upv)

            # For B and C
            upmd = etlq2gamt - 1.0
            upvd = egamt - et2_lq2

            # gradient wrt B
            dw_dB = 0.5 / w
            dgam_dB = 1j * dw_dB

            Ba1 = c0 * (0.5 * dgam_dB / gam2 + (0.5 * lq2 * gam * dgam_dB - 2.0 * dw_dB / w) * c)
            Ba2_1 = c0 * (dgam_dB * (0.5 / gam2 - 0.25 * lq2) + dw_dB / (w * gam))
            Ba2_2 = c0 * dgam_dB / gam
            Ba3 = c0 * (-0.25 * lq2 * gam * dgam_dB / alphad + dw_dB / (w * alphad))
            Ba4_1 = (S2lq * lq) * dgam_dB / w2
            Ba4 = Ba4_1 * c

            gB[ind3t] = (
                np.real(Ba1[ind] * upm)
                - np.real(((Ba2_1[ind] + Ba2_2[ind] * t1) * egamt - Ba3[ind] * egamct) * upv)
                + np.real(Ba4[ind] * upmd)
                + np.real((Ba4_1[ind] * ec) * upvd)
            )

            # gradient wrt C
            dw_dC = -alphad * dw_dB
            dgam_dC = 0.5 + 1j * dw_dC

            Ca1 = c0 * (-0.25 / alpha2 + 0.5 * dgam_dC / gam2 + (0.5 * lq2 * gam * dgam_dC - 2.0 * dw_dC / w) * c)
            Ca2_1 = c0 * (dgam_dC * (0.5 / gam2 - 0.25 * lq2) + dw_dC / (w * gam))
            Ca2_2 = c0 * dgam_dC / gam
            Ca3_1 = c0 * (0.25 / alpha2 - 0.25 * lq2 * gam * dgam_dC / alphad + dw_dC / (w * alphad))
            Ca3_2 = 0.5 * c0 / alphad
            Ca4_1 = (S2lq * lq) * dgam_dC / w2
            Ca4 = Ca4_1 * c

            gC[ind3t] = (
                np.real(Ca1[ind] * upm)
                - np.real(((Ca2_1[ind] + Ca2_2[ind] * t1) * egamt - (Ca3_1[ind] + Ca3_2[ind] * t1) * egamct) * upv)
                + np.real(Ca4[ind] * upmd)
                + np.real((Ca4_1[ind] * ec) * upvd)
            )

            # Gradient wrt lengthscale
            # DxQ terms
            la = (1.0 / lq + nu * gam) * c0
            la1 = la * c

            c0l = (S2[d] / w2) * lq
            la3 = c0l * c
            gam_2 = 0.5 * gam
            glq[ind3t] = (
                (la1[ind] * upm).real
                + ((la[ind] * ec) * upv).real
                + (la3[ind] * (-gam_2[ind] + etlq2gamt * (-t_lq2 + gam_2[ind]))).real
                + ((c0l[ind] * ec) * (-et2_lq2 * (t_lq2 + gam_2[ind]) + egamt * gam_2[ind])).real
            )

        # (2) When w_d is complex
        if np.any(wbool):
            t1 = t[ind2t]
            ind = index[ind2t]
            # Index transformation
            d = np.asarray(np.where(wbool)[0])
            indd = indD.copy()
            indd[d] = np.arange(d.size)
            ind = indd[ind]
            # Dx1 terms
            S2lq = S2[d] * (0.25 * lq)
            c0 = S2lq * np.sqrt(np.pi)
            w = 0.5 * np.sqrt(C2[d] - 4.0 * B[d])
            w2 = -w * w
            alphad = alpha[d]
            alpha2 = alphad * alphad
            gam = alphad - w
            gamc = alphad + w
            gam2 = gam * gam
            gamc2 = gamc * gamc
            c1 = 0.5 / alphad
            c21 = 0.5 / gam
            c22 = 0.5 / gamc
            c = c1 - c21
            c2 = c1 - c22
            # DxQ terms
            c0 = c0 / w2
            nu = 0.5 * lq * gam
            nuc = 0.5 * lq * gamc

            # Nx1 terms
            gamt = -gam[ind] * t1
            gamct = -gamc[ind] * t1
            egamt = np.exp(gamt)
            egamct = np.exp(gamct)
            ec = egamt * c21[ind] - egamct * c1[ind]
            ec2 = egamct * c22[ind] - egamt * c1[ind]
            # NxQ terms
            t_lq = t1 / lq
            t2_lq2 = -t_lq * t_lq

            et2_lq2 = np.exp(t2_lq2)
            etlq2gamct = np.exp(t2_lq2 + gamct)
            etlq2gamt = np.exp(t2_lq2 + gamt)

            # Upsilon Calculations using wofz
            t2_lq2 = -t_lq * t_lq  # Required when using wofz
            wnu = np.real(wofz(1j * nu))
            lwnu = np.log(wnu)

            upm = wnu[ind] - np.exp(t2_lq2 + gamt + np.log(wofz(1j * (t_lq + nu[ind])).real))
            upm[t1[:, 0] == 0.0, :] = 0.0

            nu2 = nu * nu
            z1 = nu[ind] - t_lq
            indv1 = np.where(z1 >= 0.0)
            indv2 = np.where(z1 < 0.0)
            upv = -np.exp(lwnu[ind] + gamt)
            if len(indv1[0]) > 0:
                upv[indv1] += np.exp(t2_lq2[indv1] + np.log(wofz(1j * z1[indv1]).real))
            if len(indv2[0]) > 0:
                upv[indv2] += np.exp(nu2[ind[indv2[0]], indv2[1]] + gamt[indv2[0], 0] + np.log(2.0)) - np.exp(
                    t2_lq2[indv2] + np.log(wofz(-1j * z1[indv2]).real)
                )
            upv[t1[:, 0] == 0, :] = 0.0

            wnuc = wofz(1j * nuc).real
            upmc = wnuc[ind] - np.exp(t2_lq2 + gamct + np.log(wofz(1j * (t_lq + nuc[ind])).real))
            upmc[t1[:, 0] == 0.0, :] = 0.0

            lwnuc = np.log(wnuc)
            nuc2 = nuc * nuc
            z1 = nuc[ind] - t_lq
            indv1 = np.where(z1 >= 0.0)
            indv2 = np.where(z1 < 0.0)
            upvc = -np.exp(lwnuc[ind] + gamct)
            if len(indv1[0]) > 0:
                upvc[indv1] += np.exp(t2_lq2[indv1] + np.log(wofz(1j * z1[indv1]).real))
            if len(indv2[0]) > 0:
                upvc[indv2] += np.exp(nuc2[ind[indv2[0]], indv2[1]] + gamct[indv2[0], 0] + np.log(2.0)) - np.exp(
                    t2_lq2[indv2] + np.log(wofz(-1j * z1[indv2]).real)
                )
            upvc[t1[:, 0] == 0, :] = 0.0

            # Gradient wrt S
            # NxQ terms
            c0_S = (S[d] / w2) * (lq * (np.sqrt(np.pi) * 0.5))

            K011 = c0_S * c
            K012 = c0_S * c2

            gS[ind2t] = K011[ind] * upm + K012[ind] * upmc + (c0_S[ind] * ec) * upv + (c0_S[ind] * ec2) * upvc

            # Is required to cache this, C gradient also required them
            upmd = -1.0 + etlq2gamt
            upvd = -et2_lq2 + egamt
            upmdc = -1.0 + etlq2gamct
            upvdc = -et2_lq2 + egamct

            # Gradient wrt B
            dgam_dB = 0.5 / w
            dgamc_dB = -dgam_dB

            Ba1 = c0 * (0.5 * dgam_dB / gam2 + (0.5 * lq2 * gam * dgam_dB - 1.0 / w2) * c)
            Ba3 = c0 * (-0.25 * lq2 * gam * dgam_dB / alphad + 0.5 / (w2 * alphad))
            Ba4_1 = (S2lq * lq) * dgam_dB / w2
            Ba4 = Ba4_1 * c
            Ba2_1 = c0 * (dgam_dB * (0.5 / gam2 - 0.25 * lq2) + 0.5 / (w2 * gam))
            Ba2_2 = c0 * dgam_dB / gam

            Ba1c = c0 * (0.5 * dgamc_dB / gamc2 + (0.5 * lq2 * gamc * dgamc_dB - 1.0 / w2) * c2)
            Ba3c = c0 * (-0.25 * lq2 * gamc * dgamc_dB / alphad + 0.5 / (w2 * alphad))
            Ba4_1c = (S2lq * lq) * dgamc_dB / w2
            Ba4c = Ba4_1c * c2
            Ba2_1c = c0 * (dgamc_dB * (0.5 / gamc2 - 0.25 * lq2) + 0.5 / (w2 * gamc))
            Ba2_2c = c0 * dgamc_dB / gamc

            gB[ind2t] = (
                Ba1[ind] * upm
                - ((Ba2_1[ind] + Ba2_2[ind] * t1) * egamt - Ba3[ind] * egamct) * upv
                + Ba4[ind] * upmd
                + (Ba4_1[ind] * ec) * upvd
                + Ba1c[ind] * upmc
                - ((Ba2_1c[ind] + Ba2_2c[ind] * t1) * egamct - Ba3c[ind] * egamt) * upvc
                + Ba4c[ind] * upmdc
                + (Ba4_1c[ind] * ec2) * upvdc
            )

            ##Gradient wrt C
            dw_dC = 0.5 * alphad / w
            dgam_dC = 0.5 - dw_dC
            dgamc_dC = 0.5 + dw_dC
            S2lq2 = S2lq * lq

            Ca1 = c0 * (-0.25 / alpha2 + 0.5 * dgam_dC / gam2 + (0.5 * lq2 * gam * dgam_dC + alphad / w2) * c)
            Ca2_1 = c0 * (dgam_dC * (0.5 / gam2 - 0.25 * lq2) - 0.5 * alphad / (w2 * gam))
            Ca2_2 = c0 * dgam_dC / gam
            Ca3_1 = c0 * (0.25 / alpha2 - 0.25 * lq2 * gam * dgam_dC / alphad - 0.5 / w2)
            Ca3_2 = 0.5 * c0 / alphad
            Ca4_1 = S2lq2 * (dgam_dC / w2)
            Ca4 = Ca4_1 * c

            Ca1c = c0 * (-0.25 / alpha2 + 0.5 * dgamc_dC / gamc2 + (0.5 * lq2 * gamc * dgamc_dC + alphad / w2) * c2)
            Ca2_1c = c0 * (dgamc_dC * (0.5 / gamc2 - 0.25 * lq2) - 0.5 * alphad / (w2 * gamc))
            Ca2_2c = c0 * dgamc_dC / gamc
            Ca3_1c = c0 * (0.25 / alpha2 - 0.25 * lq2 * gamc * dgamc_dC / alphad - 0.5 / w2)
            Ca3_2c = 0.5 * c0 / alphad
            Ca4_1c = S2lq2 * (dgamc_dC / w2)
            Ca4c = Ca4_1c * c2

            gC[ind2t] = (
                Ca1[ind] * upm
                - ((Ca2_1[ind] + Ca2_2[ind] * t1) * egamt - (Ca3_1[ind] + Ca3_2[ind] * t1) * egamct) * upv
                + Ca4[ind] * upmd
                + (Ca4_1[ind] * ec) * upvd
                + Ca1c[ind] * upmc
                - ((Ca2_1c[ind] + Ca2_2c[ind] * t1) * egamct - (Ca3_1c[ind] + Ca3_2c[ind] * t1) * egamt) * upvc
                + Ca4c[ind] * upmdc
                + (Ca4_1c[ind] * ec2) * upvdc
            )

            # Gradient wrt lengthscale
            # DxQ terms
            la = (1.0 / lq + nu * gam) * c0
            lac = (1.0 / lq + nuc * gamc) * c0
            la1 = la * c
            la1c = lac * c2
            t_lq2 = t_lq / lq
            c0l = (S2[d] / w2) * (0.5 * lq)
            la3 = c0l * c
            la3c = c0l * c2
            gam_2 = 0.5 * gam
            gamc_2 = 0.5 * gamc
            glq[ind2t] = (
                la1c[ind] * upmc
                + (lac[ind] * ec2) * upvc
                + la3c[ind] * (-gamc_2[ind] + etlq2gamct * (-t_lq2 + gamc_2[ind]))
                + (c0l[ind] * ec2) * (-et2_lq2 * (t_lq2 + gamc_2[ind]) + egamct * gamc_2[ind])
                + la1[ind] * upm
                + (la[ind] * ec) * upv
                + la3[ind] * (-gam_2[ind] + etlq2gamt * (-t_lq2 + gam_2[ind]))
                + (c0l[ind] * ec) * (-et2_lq2 * (t_lq2 + gam_2[ind]) + egamt * gam_2[ind])
            )

        return glq, gS, gB, gC

    def _gkfu(self, X, index, Z, index2, _B_override=None):
        index = index.reshape(
            index.size,
        )
        if _B_override is None:
            interp = self._critical_interp(self._gkfu, index, X, index, Z, index2)
            if interp is not None:
                return interp
        # TODO: reduce memory usage
        # terms that move along t
        d = np.unique(index)
        B = (self.B.values if _B_override is None else _B_override)[d]
        C = self.C[d].values
        S = self.W[d, :].values
        # Index transformation
        indd = np.arange(self.output_dim)
        indd[d] = np.arange(d.size)
        index = indd[index]
        # Check where wd becomes complex
        wbool = C * C >= 4.0 * B
        # t column
        t = X[:, 0].reshape(X.shape[0], 1)
        C = C.reshape(C.size, 1)
        B = B.reshape(B.size, 1)
        C2 = C * C
        # z row
        z = Z[:, 0].reshape(1, Z.shape[0])
        index2 = index2.reshape(
            index2.size,
        )
        lq = self.lengthscale.values.reshape((1, self.rank))
        lq2 = lq * lq

        alpha = 0.5 * C

        wbool2 = wbool[index]
        ind2t = np.where(wbool2)
        ind3t = np.where(np.logical_not(wbool2))
        # kfu = np.empty((t.size, z.size))
        glq = np.empty((t.size, z.size))
        gSdq = np.empty((t.size, z.size))
        gB = np.empty((t.size, z.size))
        gC = np.empty((t.size, z.size))

        indD = np.arange(B.size)
        # (1) when wd is real
        if np.any(np.logical_not(wbool)):
            # Indexes of index and t related to (2)
            t1 = t[ind3t]
            ind = index[ind3t]
            # Index transformation
            d = np.asarray(np.where(np.logical_not(wbool))[0])
            indd = indD.copy()
            indd[d] = np.arange(d.size)
            ind = indd[ind]
            # Dx1 terms
            w = 0.5 * np.sqrt(4.0 * B[d] - C2[d])
            alphad = alpha[d]
            gam = alphad - 1j * w
            gam_2 = 0.5 * gam
            S_w = S[d] / w
            S_wpi = S_w * (0.5 * np.sqrt(np.pi))
            # DxQ terms
            c0 = S_wpi * lq  # lq*Sdq*sqrt(pi)/(2w)
            nu = gam * lq
            nu2 = 1.0 + 0.5 * (nu * nu)
            nu *= 0.5

            # 1xM terms
            z_lq = z / lq[0, index2]
            z_lq2 = -z_lq * z_lq
            # NxQ terms
            t_lq = t1 / lq
            # DxM terms
            gamt = -gam[ind] * t1
            # NxM terms
            zt_lq = z_lq - t_lq[:, index2]
            zt_lq2 = -zt_lq * zt_lq
            ezt_lq2 = -np.exp(zt_lq2)
            ezgamt = np.exp(z_lq2 + gamt)

            # Upsilon calculations
            fullind = np.ix_(ind, index2)
            upsi = -np.exp(z_lq2 + gamt + np.log(wofz(1j * (z_lq + nu[fullind]))))
            tz = t1 - z
            z1 = zt_lq + nu[fullind]
            indv1 = np.where(z1.real >= 0.0)
            indv2 = np.where(z1.real < 0.0)
            if len(indv1[0]) > 0:
                upsi[indv1] += np.exp(zt_lq2[indv1] + np.log(wofz(1j * z1[indv1])))
            if len(indv2[0]) > 0:
                nua2 = nu[ind[indv2[0]], index2[indv2[1]]] ** 2
                upsi[indv2] += np.exp(nua2 - gam[ind[indv2[0]], 0] * tz[indv2] + np.log(2.0)) - np.exp(
                    zt_lq2[indv2] + np.log(wofz(-1j * z1[indv2]))
                )
            upsi[t1[:, 0] == 0.0, :] = 0.0

            # Gradient wrt S
            # DxQ term
            Sa1 = lq * (0.5 * np.sqrt(np.pi)) / w

            gSdq[ind3t] = Sa1[np.ix_(ind, index2)] * upsi.imag

            # Gradient wrt lq
            la1 = S_wpi * nu2
            la2 = S_w * lq
            uplq = ezt_lq2 * (gam_2[ind])
            uplq += ezgamt * (-z_lq / lq[0, index2] + gam_2[ind])

            glq[ind3t] = (la1[np.ix_(ind, index2)] * upsi).imag
            glq[ind3t] += la2[np.ix_(ind, index2)] * uplq.imag

            # Gradient wrt B
            # Dx1 terms
            dw_dB = 0.5 / w
            dgam_dB = -1j * dw_dB
            # DxQ terms
            Ba1 = -c0 * dw_dB / w  # DXQ
            Ba2 = c0 * dgam_dB  # DxQ
            Ba3 = lq2 * gam_2  # DxQ
            Ba4 = (dgam_dB * S_w) * (0.5 * lq2)  # DxQ

            gB[ind3t] = (
                (Ba1[np.ix_(ind, index2)] + Ba2[np.ix_(ind, index2)] * (Ba3[np.ix_(ind, index2)] - (t1 - z))) * upsi
            ).imag + (Ba4[np.ix_(ind, index2)] * (ezt_lq2 + ezgamt)).imag

            # Gradient wrt C (it uses some calculations performed in B)
            # Dx1 terms
            dw_dC = -0.5 * alphad / w
            dgam_dC = 0.5 - 1j * dw_dC
            # DxQ terms
            Ca1 = -c0 * dw_dC / w  # DXQ
            Ca2 = c0 * dgam_dC  # DxQ
            Ca4 = (dgam_dC * S_w) * (0.5 * lq2)  # DxQ

            gC[ind3t] = (
                (Ca1[np.ix_(ind, index2)] + Ca2[np.ix_(ind, index2)] * (Ba3[np.ix_(ind, index2)] - (t1 - z))) * upsi
            ).imag + (Ca4[np.ix_(ind, index2)] * (ezt_lq2 + ezgamt)).imag

        # (2) when wd is complex
        if np.any(wbool):
            # Indexes of index and t related to (2)
            t1 = t[ind2t]
            ind = index[ind2t]
            # Index transformation
            d = np.asarray(np.where(wbool)[0])
            indd = indD.copy()
            indd[d] = np.arange(d.size)
            ind = indd[ind]
            # Dx1 terms
            w = 0.5 * np.sqrt(C2[d] - 4.0 * B[d])
            w2 = w * w
            alphad = alpha[d]
            gam = alphad - w
            gamc = alphad + w
            # DxQ terms
            S_w = -S[d] / w  # minus is given by j*j
            S_wpi = S_w * (0.25 * np.sqrt(np.pi))

            c0 = S_wpi * lq
            gam_2 = 0.5 * gam
            gamc_2 = 0.5 * gamc
            nu = gam * lq
            nuc = gamc * lq
            nu2 = 1.0 + 0.5 * (nu * nu)
            nuc2 = 1.0 + 0.5 * (nuc * nuc)
            nu *= 0.5
            nuc *= 0.5
            # 1xM terms
            z_lq = z / lq[0, index2]
            z_lq2 = -z_lq * z_lq
            # Nx1
            gamt = -gam[ind] * t1
            gamct = -gamc[ind] * t1
            # NxQ terms
            t_lq = t1 / lq[0, index2]
            # NxM terms
            zt_lq = z_lq - t_lq
            zt_lq2 = -zt_lq * zt_lq
            ezt_lq2 = -np.exp(zt_lq2)
            ezgamt = np.exp(z_lq2 + gamt)
            ezgamct = np.exp(z_lq2 + gamct)

            # Upsilon calculations
            fullind = np.ix_(ind, index2)
            upsi1 = -np.exp(z_lq2 + gamct + np.log(wofz(1j * (z_lq + nuc[fullind])).real))
            tz = t1 - z
            z1 = zt_lq + nuc[fullind]
            indv1 = np.where(z1 >= 0.0)
            indv2 = np.where(z1 < 0.0)
            if len(indv1[0]) > 0:
                upsi1[indv1] += np.exp(zt_lq2[indv1] + np.log(wofz(1j * z1[indv1]).real))
            if len(indv2[0]) > 0:
                nuac2 = nuc[ind[indv2[0]], index2[indv2[1]]] ** 2
                upsi1[indv2] += np.exp(nuac2 - gamc[ind[indv2[0]], 0] * tz[indv2] + np.log(2.0)) - np.exp(
                    zt_lq2[indv2] + np.log(wofz(-1j * z1[indv2]).real)
                )
            upsi1[t1[:, 0] == 0.0, :] = 0.0

            upsi2 = -np.exp(z_lq2 + gamt + np.log(wofz(1j * (z_lq + nu[fullind])).real))
            z1 = zt_lq + nu[fullind]
            indv1 = np.where(z1 >= 0.0)
            indv2 = np.where(z1 < 0.0)
            if len(indv1[0]) > 0:
                upsi2[indv1] += np.exp(zt_lq2[indv1] + np.log(wofz(1j * z1[indv1]).real))
            if len(indv2[0]) > 0:
                nua2 = nu[ind[indv2[0]], index2[indv2[1]]] ** 2
                upsi2[indv2] += np.exp(nua2 - gam[ind[indv2[0]], 0] * tz[indv2] + np.log(2.0)) - np.exp(
                    zt_lq2[indv2] + np.log(wofz(-1j * z1[indv2]).real)
                )
            upsi2[t1[:, 0] == 0.0, :] = 0.0

            # Gradient wrt lq
            la1 = S_wpi * nu2
            la1c = S_wpi * nuc2
            la2 = S_w * (0.5 * lq)
            uplq = (
                ezt_lq2 * (gamc_2[ind])
                + ezgamct * (-z_lq / lq[0, index2] + gamc_2[ind])
                - ezt_lq2 * (gam_2[ind])
                - ezgamt * (-z_lq / lq[0, index2] + gam_2[ind])
            )

            glq[ind2t] = (
                la1c[np.ix_(ind, index2)] * upsi1 - la1[np.ix_(ind, index2)] * upsi2 + la2[np.ix_(ind, index2)] * uplq
            )

            # Gradient wrt S
            Sa1 = (lq * (-0.25 * np.sqrt(np.pi))) / w

            gSdq[ind2t] = Sa1[np.ix_(ind, index2)] * (upsi1 - upsi2)

            # Gradient wrt B
            # Dx1 terms
            dgam_dB = 0.5 / w
            dgamc_dB = -dgam_dB
            # DxQ terms
            Ba1 = 0.5 * (c0 / w2)
            Ba2 = c0 * dgam_dB
            Ba3 = lq2 * gam_2
            Ba4 = (dgam_dB * S_w) * (0.25 * lq2)

            Ba2c = c0 * dgamc_dB
            Ba3c = lq2 * gamc_2
            Ba4c = (dgamc_dB * S_w) * (0.25 * lq2)

            gB[ind2t] = (
                (Ba1[np.ix_(ind, index2)] + Ba2c[np.ix_(ind, index2)] * (Ba3c[np.ix_(ind, index2)] - (t1 - z))) * upsi1
                + Ba4c[np.ix_(ind, index2)] * (ezt_lq2 + ezgamct)
                - (Ba1[np.ix_(ind, index2)] + Ba2[np.ix_(ind, index2)] * (Ba3[np.ix_(ind, index2)] - (t1 - z))) * upsi2
                - Ba4[np.ix_(ind, index2)] * (ezt_lq2 + ezgamt)
            )

            # Gradient wrt C
            # Dx1 terms
            dgam_dC = 0.5 - 0.5 * (alphad / w)
            dgamc_dC = 0.5 + 0.5 * (alphad / w)
            # DxQ terms
            Ca1 = -c0 * (0.5 * alphad / w2)
            Ca2 = c0 * dgam_dC
            Ca4 = (dgam_dC * S_w) * (0.25 * lq2)

            Ca2c = c0 * dgamc_dC
            Ca4c = (dgamc_dC * S_w) * (0.25 * lq2)

            gC[ind2t] = (
                (Ca1[np.ix_(ind, index2)] + Ca2c[np.ix_(ind, index2)] * (Ba3c[np.ix_(ind, index2)] - (t1 - z))) * upsi1
                + Ca4c[np.ix_(ind, index2)] * (ezt_lq2 + ezgamct)
                - (Ca1[np.ix_(ind, index2)] + Ca2[np.ix_(ind, index2)] * (Ba3[np.ix_(ind, index2)] - (t1 - z))) * upsi2
                - Ca4[np.ix_(ind, index2)] * (ezt_lq2 + ezgamt)
            )

        return glq, gSdq, gB, gC

    # TODO: reduce memory usage
    def _gkfu_z(self, X, index, Z, index2, _B_override=None):  # Kfu(t,z)
        index = index.reshape(
            index.size,
        )
        if _B_override is None:
            interp = self._critical_interp(self._gkfu_z, index, X, index, Z, index2)
            if interp is not None:
                return interp
        # terms that move along t
        d = np.unique(index)
        B = (self.B.values if _B_override is None else _B_override)[d]
        C = self.C[d].values
        S = self.W[d, :].values
        # Index transformation
        indd = np.arange(self.output_dim)
        indd[d] = np.arange(d.size)
        index = indd[index]
        # Check where wd becomes complex
        wbool = C * C >= 4.0 * B
        wbool2 = wbool[index]
        ind2t = np.where(wbool2)
        ind3t = np.where(np.logical_not(wbool2))
        # t column
        t = X[:, 0].reshape(X.shape[0], 1)
        C = C.reshape(C.size, 1)
        B = B.reshape(B.size, 1)
        C2 = C * C
        alpha = 0.5 * C
        # z row
        z = Z[:, 0].reshape(1, Z.shape[0])
        index2 = index2.reshape(
            index2.size,
        )
        lq = self.lengthscale.values.reshape((1, self.rank))

        # kfu = np.empty((t.size, z.size))
        gz = np.empty((t.size, z.size))
        indD = np.arange(B.size)
        # (1) when wd is real
        if np.any(np.logical_not(wbool)):
            # Indexes of index and t related to (2)
            t1 = t[ind3t]
            ind = index[ind3t]
            # TODO: Find a better way of doing this
            # Index transformation
            d = np.asarray(np.where(np.logical_not(wbool))[0])
            indd = indD.copy()
            indd[d] = np.arange(d.size)
            ind = indd[ind]
            # Dx1 terms
            w = 0.5 * np.sqrt(4.0 * B[d] - C2[d])
            alphad = alpha[d]
            gam = alphad - 1j * w
            S_w = S[d] / w
            S_wpi = S_w * (0.5 * np.sqrt(np.pi))
            # DxQ terms
            c0 = S_wpi * lq  # lq*Sdq*sqrt(pi)/(2w)
            nu = (0.5 * gam) * lq

            # 1xM terms
            z_lq = z / lq[0, index2]
            z_lq2 = -z_lq * z_lq
            # NxQ terms
            t_lq = t1 / lq
            # DxM terms
            gamt = -gam[ind] * t1
            # NxM terms
            zt_lq = z_lq - t_lq[:, index2]
            zt_lq2 = -zt_lq * zt_lq
            # ezt_lq2 = -np.exp(zt_lq2)
            ezgamt = np.exp(z_lq2 + gamt)

            # Upsilon calculations
            fullind = np.ix_(ind, index2)
            upsi = -np.exp(z_lq2 + gamt + np.log(wofz(1j * (z_lq + nu[fullind]))))
            tz = t1 - z
            z1 = zt_lq + nu[fullind]
            indv1 = np.where(z1.real >= 0.0)
            indv2 = np.where(z1.real < 0.0)
            if len(indv1[0]) > 0:
                upsi[indv1] += np.exp(zt_lq2[indv1] + np.log(wofz(1j * z1[indv1])))
            if len(indv2[0]) > 0:
                nua2 = nu[ind[indv2[0]], index2[indv2[1]]] ** 2
                upsi[indv2] += np.exp(nua2 - gam[ind[indv2[0]], 0] * tz[indv2] + np.log(2.0)) - np.exp(
                    zt_lq2[indv2] + np.log(wofz(-1j * z1[indv2]))
                )
            upsi[t1[:, 0] == 0.0, :] = 0.0

            # Gradient wrt z
            za1 = c0 * gam
            # za2 = S_w
            gz[ind3t] = (za1[np.ix_(ind, index2)] * upsi).imag + S_w[np.ix_(ind, index2)] * ezgamt.imag

        # (2) when wd is complex
        if np.any(wbool):
            # Indexes of index and t related to (2)
            t1 = t[ind2t]
            ind = index[ind2t]
            # Index transformation
            d = np.asarray(np.where(wbool)[0])
            indd = indD.copy()
            indd[d] = np.arange(d.size)
            ind = indd[ind]
            # Dx1 terms
            w = 0.5 * np.sqrt(C2[d] - 4.0 * B[d])
            alphad = alpha[d]
            gam = alphad - w
            gamc = alphad + w
            # DxQ terms
            S_w = -S[d] / w  # minus is given by j*j
            S_wpi = S_w * (0.25 * np.sqrt(np.pi))
            c0 = S_wpi * lq
            nu = 0.5 * gam * lq
            nuc = 0.5 * gamc * lq

            # 1xM terms
            z_lq = z / lq[0, index2]
            z_lq2 = -z_lq * z_lq
            # Nx1
            gamt = -gam[ind] * t1
            gamct = -gamc[ind] * t1
            # NxQ terms
            t_lq = t1 / lq
            # NxM terms
            zt_lq = z_lq - t_lq[:, index2]
            ezgamt = np.exp(z_lq2 + gamt)
            ezgamct = np.exp(z_lq2 + gamct)

            # Upsilon calculations
            zt_lq2 = -zt_lq * zt_lq
            fullind = np.ix_(ind, index2)
            upsi1 = -np.exp(z_lq2 + gamct + np.log(wofz(1j * (z_lq + nuc[fullind])).real))
            tz = t1 - z
            z1 = zt_lq + nuc[fullind]
            indv1 = np.where(z1 >= 0.0)
            indv2 = np.where(z1 < 0.0)
            if len(indv1[0]) > 0:
                upsi1[indv1] += np.exp(zt_lq2[indv1] + np.log(wofz(1j * z1[indv1]).real))
            if len(indv2[0]) > 0:
                nuac2 = nuc[ind[indv2[0]], index2[indv2[1]]] ** 2
                upsi1[indv2] += np.exp(nuac2 - gamc[ind[indv2[0]], 0] * tz[indv2] + np.log(2.0)) - np.exp(
                    zt_lq2[indv2] + np.log(wofz(-1j * z1[indv2]).real)
                )
            upsi1[t1[:, 0] == 0.0, :] = 0.0

            upsi2 = -np.exp(z_lq2 + gamt + np.log(wofz(1j * (z_lq + nu[fullind])).real))
            z1 = zt_lq + nu[fullind]
            indv1 = np.where(z1 >= 0.0)
            indv2 = np.where(z1 < 0.0)
            if len(indv1[0]) > 0:
                upsi2[indv1] += np.exp(zt_lq2[indv1] + np.log(wofz(1j * z1[indv1]).real))
            if len(indv2[0]) > 0:
                nua2 = nu[ind[indv2[0]], index2[indv2[1]]] ** 2
                upsi2[indv2] += np.exp(nua2 - gam[ind[indv2[0]], 0] * tz[indv2] + np.log(2.0)) - np.exp(
                    zt_lq2[indv2] + np.log(wofz(-1j * z1[indv2]).real)
                )
            upsi2[t1[:, 0] == 0.0, :] = 0.0

            # Gradient wrt z
            za1 = c0 * gam
            za1c = c0 * gamc
            za2 = 0.5 * S_w
            gz[ind2t] = (
                za1c[np.ix_(ind, index2)] * upsi1
                - za1[np.ix_(ind, index2)] * upsi2
                + za2[np.ix_(ind, index2)] * (ezgamct - ezgamt)
            )
        return gz


_LFM_CRIT_TOL = 1e-10


def _lfm_upsilon1(t, z, gamma, lq):
    """Complex LFM Upsilon_1(t, z; gamma, lq) evaluated stably via wofz in the upper half-plane."""
    t_arr, z_arr = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(z, dtype=float))
    nu = 0.5 * gamma * lq
    u1 = (z_arr - t_arr) / lq + nu
    u2 = z_arr / lq + nu
    e1 = np.exp(-(((t_arr - z_arr) / lq) ** 2))
    e2 = np.exp(-((z_arr / lq) ** 2) - gamma * t_arr)

    neg1 = np.real(u1) < 0.0
    neg2 = np.real(u2) < 0.0

    w1 = wofz(np.where(neg1, -1j * u1, 1j * u1))
    w2 = wofz(np.where(neg2, -1j * u2, 1j * u2))
    term1 = np.where(neg1, -e1 * w1, e1 * w1)
    term2 = np.where(neg2, -e2 * w2, e2 * w2)
    res = term1 - term2

    diff_sign = neg1 ^ neg2
    if np.any(diff_sign):
        extra = 2.0 * np.exp(nu * nu - gamma * (t_arr[diff_sign] - z_arr[diff_sign]))
        res = res.astype(np.complex128, copy=False)
        res[diff_sign] += np.where(neg1[diff_sign], extra, -extra)
    return res


def _lfm_dupsilon1_dgamma(t, z, gamma, lq, ups=None):
    """Derivative d/d(gamma) Upsilon_1(t, z; gamma, lq)."""
    t_arr, z_arr = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(z, dtype=float))
    if ups is None:
        ups = _lfm_upsilon1(t_arr, z_arr, gamma, lq)
    e1 = np.exp(-(((t_arr - z_arr) / lq) ** 2))
    e2 = np.exp(-((z_arr / lq) ** 2) - gamma * t_arr)
    return (0.5 * gamma * lq * lq - (t_arr - z_arr)) * ups + (lq / np.sqrt(np.pi)) * (e2 - e1)


def _lfm_H(t1, t2, g1, g2, lq):
    """H(t1, t2; g1, g2, lq) = (Upsilon_1(t1, t2; g1, lq) - exp(-g2*t2) * Upsilon_1(t1, 0; g1, lq)) / (g1 + g2)."""
    u1 = _lfm_upsilon1(t1, t2, g1, lq)
    u0 = _lfm_upsilon1(t1, 0.0, g1, lq)
    return (u1 - np.exp(-g2 * t2) * u0) / (g1 + g2)


def _lfm_dH_dg1(t1, t2, g1, g2, lq):
    """d/dg1 H(t1, t2; g1, g2, lq)."""
    u1 = _lfm_upsilon1(t1, t2, g1, lq)
    u0 = _lfm_upsilon1(t1, 0.0, g1, lq)
    du1 = _lfm_dupsilon1_dgamma(t1, t2, g1, lq, ups=u1)
    du0 = _lfm_dupsilon1_dgamma(t1, 0.0, g1, lq, ups=u0)
    e2 = np.exp(-g2 * t2)
    s = g1 + g2
    H = (u1 - e2 * u0) / s
    return (du1 - e2 * du0 - H) / s


def _lfm_dH_dg2(t1, t2, g1, g2, lq):
    """d/dg2 H(t1, t2; g1, g2, lq)."""
    u1 = _lfm_upsilon1(t1, t2, g1, lq)
    u0 = _lfm_upsilon1(t1, 0.0, g1, lq)
    e2 = np.exp(-g2 * t2)
    s = g1 + g2
    H = (u1 - e2 * u0) / s
    return (t2 * e2 * u0 - H) / s


def _lfm_d2H_dg1dg2(t1, t2, g1, g2, lq):
    """d^2/(dg1 dg2) H(t1, t2; g1, g2, lq)."""
    u1 = _lfm_upsilon1(t1, t2, g1, lq)
    u0 = _lfm_upsilon1(t1, 0.0, g1, lq)
    du1 = _lfm_dupsilon1_dgamma(t1, t2, g1, lq, ups=u1)
    du0 = _lfm_dupsilon1_dgamma(t1, 0.0, g1, lq, ups=u0)
    e2 = np.exp(-g2 * t2)
    s = g1 + g2
    H = (u1 - e2 * u0) / s
    dH_dg1 = (du1 - e2 * du0 - H) / s
    dH_dg2 = (t2 * e2 * u0 - H) / s
    return (t2 * e2 * du0 - dH_dg1 - dH_dg2) / s


def _lfm_modes(C, B):
    """Return (is_crit, alpha, gamma, gamma_tilde, delta) for an oscillator with damping C and spring B."""
    alpha = 0.5 * C
    disc = B - alpha * alpha
    scale = max(abs(B), alpha * alpha, 1.0)
    if abs(disc) <= _LFM_CRIT_TOL * scale:
        return True, alpha, alpha, alpha, 0.0
    if disc > 0.0:
        w = np.sqrt(disc)
        gamma = complex(alpha, w)
        gamma_t = complex(alpha, -w)
        delta = complex(0.0, 2.0 * w)
    else:
        wt = np.sqrt(-disc)
        gamma = alpha - wt
        gamma_t = alpha + wt
        delta = -2.0 * wt
    return False, alpha, gamma, gamma_t, delta


def _lfm_kff_pair(t1, t2, C1, B1, C2, B2, lq):
    """Unit-sensitivity LFM output-output covariance matrix of shape (len(t1), len(t2)).

    Handles underdamped, overdamped, and exact critically damped (C^2 = 4B) pairs.
    """
    t1_col = np.asarray(t1, dtype=float)[:, None]
    t2_row = np.asarray(t2, dtype=float)[None, :]
    t2_col = t2_row.T
    t1_row = t1_col.T

    crit1, a1, g1, gt1, d1 = _lfm_modes(C1, B1)
    crit2, a2, g2, gt2, d2 = _lfm_modes(C2, B2)

    def P(ga, gb):
        return _lfm_H(t1_col, t2_row, ga, gb, lq) + _lfm_H(t2_col, t1_row, gb, ga, lq).T

    def dP_dg1(ga, gb):
        return _lfm_dH_dg1(t1_col, t2_row, ga, gb, lq) + _lfm_dH_dg2(t2_col, t1_row, gb, ga, lq).T

    def dP_dg2(ga, gb):
        return _lfm_dH_dg2(t1_col, t2_row, ga, gb, lq) + _lfm_dH_dg1(t2_col, t1_row, gb, ga, lq).T

    def d2P(ga, gb):
        return _lfm_d2H_dg1dg2(t1_col, t2_row, ga, gb, lq) + _lfm_d2H_dg1dg2(t2_col, t1_row, gb, ga, lq).T

    if not crit1 and not crit2:
        val = (P(gt1, gt2) - P(gt1, g2) - P(g1, gt2) + P(g1, g2)) / (d1 * d2)
    elif crit1 and not crit2:
        val = -(dP_dg1(a1, gt2) - dP_dg1(a1, g2)) / d2
    elif not crit1 and crit2:
        val = -(dP_dg2(gt1, a2) - dP_dg2(g1, a2)) / d1
    else:
        val = d2P(a1, a2)

    return np.real((0.5 * np.sqrt(np.pi) * lq) * val)
