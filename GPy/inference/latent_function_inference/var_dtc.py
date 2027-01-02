# Copyright (c) 2012, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

from .posterior import Posterior
from ...util.linalg import mdot, jitchol, backsub_both_sides, tdot, dtrtrs, dtrtri, dpotri, dpotrs, symmetrify
from ...util.sparse_linalg import parse_sparse_linalg, factor_I_plus_AA
from ...util import diag
from GPy.core.parameterization.variational import VariationalPosterior
import numpy as np
from . import LatentFunctionInference

log_2_pi = np.log(2 * np.pi)
import logging

logger = logging.getLogger("vardtc")


class VarDTC(LatentFunctionInference):
    """
    An object for inference when the likelihood is Gaussian, but we want to do sparse inference.

    The function self.inference returns a Posterior object, which summarizes
    the posterior.

    For efficiency, we sometimes work with the cholesky of Y*Y.T. To save repeatedly recomputing this, we cache it.

    :param sparse_linalg: Inducing-side factor of ``I+A`` (CIP-0013). One of
        ``'lq'`` (default since 1.20; Seeger LQ of ``[I, F]``), ``'stable'``
        (whitened Gram+chol; the 1.16 behaviour, kept as an escape hatch), or ``'legacy'`` (not yet implemented).
        Orthogonal to the choice of inference class.
    :param float const_jitter: constant added to the diagonal of ``Kuu`` (the covariance of the
        inducing values) before it is factorised. The default is 1e-8. The sparse
        approximations used to differ in this convention (VarDTC 1e-8, FITC 1e-6), and so do other
        frameworks, so results agree across them only to about the jitter's relative effect
        when ``Kuu`` is ill conditioned. Pass the same value to compare like with like.
        VarDTC also uses it as the floor on the Gaussian noise variance when forming the noise precision.
    """

    DEFAULT_CONST_JITTER = 1e-8
    const_jitter = DEFAULT_CONST_JITTER
    #: Delegate the certain-inputs homoscedastic case to ``var_dtc_ops`` (CIP-0016).
    #: Set False (class or instance) to force the legacy path, e.g. for regression tests.
    use_pure_ops = True

    def __init__(self, limit=1, sparse_linalg="lq", const_jitter=DEFAULT_CONST_JITTER):
        from GPy.core.parameterization.caching import Cacher

        self.limit = limit
        self.const_jitter = const_jitter
        self._sparse_linalg = parse_sparse_linalg(sparse_linalg)
        self.get_trYYT = Cacher(self._get_trYYT, limit)
        self.get_YYTfactor = Cacher(self._get_YYTfactor, limit)

    @property
    def sparse_linalg(self):
        return self._sparse_linalg

    @sparse_linalg.setter
    def sparse_linalg(self, mode):
        self._sparse_linalg = parse_sparse_linalg(mode)

    def to_dict(self):
        """
        Convert the object into a json serializable dictionary.

        :return dict: json serializable dictionary containing the needed information to instantiate the object
        """
        input_dict = super(VarDTC, self)._save_to_input_dict()
        input_dict["class"] = "GPy.inference.latent_function_inference.var_dtc.VarDTC"
        input_dict["limit"] = self.limit
        input_dict["sparse_linalg"] = self._sparse_linalg
        input_dict["const_jitter"] = self.const_jitter
        return input_dict

    @staticmethod
    def _build_from_input_dict(inference_class, input_dict):
        # Dicts written before CIP-0013 have no "sparse_linalg" and were computed with the stable path.
        input_dict.setdefault("sparse_linalg", "stable")
        return inference_class(**input_dict)

    def set_limit(self, limit):
        self.get_trYYT.limit = limit
        self.get_YYTfactor.limit = limit

    def _get_trYYT(self, Y):
        return np.einsum("ij,ij->", Y, Y)
        # faster than, but same as:
        # return np.sum(np.square(Y))

    def __getstate__(self):
        # has to be overridden, as Cacher objects cannot be pickled.
        return self.limit, self._sparse_linalg

    def __setstate__(self, state):
        # has to be overridden, as Cacher objects cannot be pickled.
        # Accept tuple or list (limit, sparse_linalg); older pickles stored only limit.
        if isinstance(state, (tuple, list)) and len(state) == 2 and isinstance(state[1], str):
            self.limit, sparse_linalg = state
        elif isinstance(state, (tuple, list)) and len(state) == 1:
            self.limit = state[0]
            sparse_linalg = "stable"
        else:
            self.limit = state
            sparse_linalg = "stable"
        self._sparse_linalg = parse_sparse_linalg(sparse_linalg)
        from GPy.core.parameterization.caching import Cacher

        self.get_trYYT = Cacher(self._get_trYYT, self.limit)
        self.get_YYTfactor = Cacher(self._get_YYTfactor, self.limit)

    def _get_YYTfactor(self, Y):
        """
        find a matrix L which satisfies LLT = YYT.

        Note that L may have fewer columns than Y.
        """
        N, D = Y.shape
        if N >= D:
            return Y.view(np.ndarray)
        else:
            return jitchol(tdot(Y))

    def get_VVTfactor(self, Y, prec):
        return Y * prec  # TODO cache this, and make it effective

    def _inference_pure_ops(self, kern, X, Z, likelihood, Y, Y_metadata, mean, precision, VVT_factor):
        """Certain-inputs homoscedastic case via the pure ops (CIP-0016 Phase 2).

        Same posterior, log marginal and grad_dict as the legacy path below.
        Raises ``np.linalg.LinAlgError`` if ``Kmm`` cannot be factorised, so the
        caller can fall back to the jittered legacy path.
        """
        from . import var_dtc_ops as ops

        Kmm_raw = kern.K(Z)
        Kmn = kern.K(X, Z).T
        Kdiag = kern.Kdiag(X)
        noise = float(np.squeeze(likelihood.gaussian_variance(Y_metadata)))
        log_marginal, state, g = ops.condition_with_gradients(
            Kmm_raw, Kmn, Kdiag, Y - mean, noise, self._sparse_linalg, self.const_jitter
        )
        # Legacy returns the log marginal with the shape of the (1, 1) precision.
        log_marginal = np.reshape(log_marginal, precision.shape)
        dL_dR = None if likelihood.size == 0 else g.dL_dnoise
        dL_dthetaL = likelihood.exact_inference_gradients(dL_dR, Y_metadata)
        grad_dict = {
            "dL_dKmm": g.dL_dKmm,
            "dL_dKdiag": g.dL_dKdiag,
            "dL_dKnm": g.dL_dKnm,
            "dL_dthetaL": dL_dthetaL,
            "dL_dm": g.dL_dm,
        }
        Kmm = Kmm_raw.copy()
        diag.add(Kmm, self.const_jitter)
        post = Posterior(
            woodbury_inv=state.woodbury_inv,
            woodbury_vector=state.woodbury_vector,
            K=Kmm,
            mean=None,
            cov=None,
            K_chol=state.Lm,
        )
        return post, log_marginal, grad_dict

    def inference(
        self,
        kern,
        X,
        Z,
        likelihood,
        Y,
        Y_metadata=None,
        mean_function=None,
        precision=None,
        Lm=None,
        dL_dKmm=None,
        psi0=None,
        psi1=None,
        psi2=None,
        Z_tilde=None,
    ):
        num_data, output_dim = Y.shape
        num_inducing = Z.shape[0]

        uncertain_inputs = isinstance(X, VariationalPosterior)

        mean = mean_function.f(X) if mean_function is not None else 0

        precision_was_default = precision is None
        if precision is None:
            # assume Gaussian likelihood
            precision = 1.0 / np.fmax(likelihood.gaussian_variance(Y_metadata), self.const_jitter)

        if precision.ndim == 1:
            precision = precision[:, None]
        het_noise = precision.size > 1
        if (het_noise or uncertain_inputs) and mean_function is not None:
            raise ValueError("Mean function not implemented with uncertain inputs or heteroscedasticity")

        VVT_factor = precision * (Y - mean)
        trYYT = self.get_trYYT(Y - mean)

        if (
            self.use_pure_ops
            and not uncertain_inputs
            and not het_noise
            and precision_was_default
            and Lm is None
            and dL_dKmm is None
            and psi0 is None
            and psi1 is None
            and Z_tilde is None
            and self._sparse_linalg in ("stable", "lq")
        ):
            try:
                return self._inference_pure_ops(kern, X, Z, likelihood, Y, Y_metadata, mean, precision, VVT_factor)
            except np.linalg.LinAlgError:
                # Kmm not numerically PD: the legacy path retries with growing jitter (jitchol).
                logger.info("pure-ops VarDTC hit a LinAlgError; falling back to the legacy jitchol path.")

        # kernel computations, using BGPLVM notation
        if Lm is None:
            Kmm = kern.K(Z).copy()
            diag.add(Kmm, self.const_jitter)
            Lm = jitchol(Kmm)
        else:
            Kmm = tdot(Lm)
            symmetrify(Kmm)

        # The rather complex computations of A, and the psi stats
        if uncertain_inputs:
            if psi0 is None:
                psi0 = kern.psi0(Z, X)
            if psi1 is None:
                psi1 = kern.psi1(Z, X)
            if het_noise:
                if psi2 is None:
                    psi2_beta = (kern.psi2n(Z, X) * precision[:, :, None]).sum(0)
                else:
                    psi2_beta = (psi2 * precision[:, :, None]).sum(0)
            else:
                if psi2 is None:
                    psi2_beta = kern.psi2(Z, X) * precision
                elif psi2.ndim == 3:
                    psi2_beta = psi2.sum(0) * precision
                else:
                    psi2_beta = psi2 * precision
            LmInv = dtrtri(Lm)
            A = LmInv.dot(psi2_beta.dot(LmInv.T))
            # ψ₂ path already yields the Gram; LQ needs an explicit feature
            # factor (CIP-0013 v1). Fall back to StableFactor chol(I+A).
            if self._sparse_linalg == "lq":
                logger.info(
                    "VarDTC sparse_linalg='lq' with uncertain inputs uses "
                    "stable chol(I+A) for now (no tall feature factor)."
                )
            B = np.eye(num_inducing) + A
            LB = jitchol(B)
        else:
            if psi0 is None:
                psi0 = kern.Kdiag(X)
            if psi1 is None:
                psi1 = kern.K(X, Z)
            tmp = psi1 * np.sqrt(precision) if het_noise else psi1 * np.sqrt(precision)
            tmp, _ = dtrtrs(Lm, tmp.T, lower=1)
            # tmp is M×N whitened features F; A = F F.T; factor I+A via mode.
            LB, A, _ = factor_I_plus_AA(tmp, self._sparse_linalg, return_Q=False)
            B = np.eye(num_inducing) + A

        # back substutue C into psi1Vf
        tmp, _ = dtrtrs(Lm, psi1.T, lower=1, trans=0)
        _LBi_Lmi_psi1, _ = dtrtrs(LB, tmp, lower=1, trans=0)
        _LBi_Lmi_psi1Vf = np.dot(_LBi_Lmi_psi1, VVT_factor)
        tmp, _ = dtrtrs(LB, _LBi_Lmi_psi1Vf, lower=1, trans=1)
        Cpsi1Vf, _ = dtrtrs(Lm, tmp, lower=1, trans=1)

        # data fit and derivative of L w.r.t. Kmm
        # The Woodbury correction needs beta^2 overall: beta from VVT_factor and
        # one more beta because _LBi_Lmi_psi1 is built from the unscaled psi1.
        dL_dm = -precision * _LBi_Lmi_psi1.T.dot(_LBi_Lmi_psi1.dot(VVT_factor)) + VVT_factor

        delit = tdot(_LBi_Lmi_psi1Vf)
        data_fit = np.trace(delit)
        DBi_plus_BiPBi = backsub_both_sides(LB, output_dim * np.eye(num_inducing) + delit)
        if dL_dKmm is None:
            delit = -0.5 * DBi_plus_BiPBi
            delit += -0.5 * B * output_dim
            delit += output_dim * np.eye(num_inducing)
            # Compute dL_dKmm
            dL_dKmm = backsub_both_sides(Lm, delit)

        # derivatives of L w.r.t. psi
        dL_dpsi0, dL_dpsi1, dL_dpsi2 = _compute_dL_dpsi(
            num_inducing,
            num_data,
            output_dim,
            precision,
            Lm,
            VVT_factor,
            Cpsi1Vf,
            DBi_plus_BiPBi,
            psi1,
            het_noise,
            uncertain_inputs,
        )

        # log marginal likelihood
        log_marginal = _compute_log_marginal_likelihood(
            likelihood, num_data, output_dim, precision, het_noise, psi0, A, LB, trYYT, data_fit, Y
        )

        if Z_tilde is not None:
            # This is a correction term for the log marginal likelihood
            # In EP this is log Z_tilde, which is the difference between the
            # Gaussian marginal and Z_EP
            log_marginal += Z_tilde

        # noise derivatives
        dL_dR = _compute_dL_dR(
            likelihood,
            het_noise,
            uncertain_inputs,
            LB,
            _LBi_Lmi_psi1Vf,
            DBi_plus_BiPBi,
            Lm,
            A,
            psi0,
            psi1,
            precision,
            data_fit,
            num_data,
            output_dim,
            trYYT,
            Y,
            VVT_factor,
        )

        dL_dthetaL = likelihood.exact_inference_gradients(dL_dR, Y_metadata)

        # put the gradients in the right places
        if uncertain_inputs:
            grad_dict = {
                "dL_dKmm": dL_dKmm,
                "dL_dpsi0": dL_dpsi0,
                "dL_dpsi1": dL_dpsi1,
                "dL_dpsi2": dL_dpsi2,
                "dL_dthetaL": dL_dthetaL,
            }
        else:
            grad_dict = {
                "dL_dKmm": dL_dKmm,
                "dL_dKdiag": dL_dpsi0,
                "dL_dKnm": dL_dpsi1,
                "dL_dthetaL": dL_dthetaL,
                "dL_dm": dL_dm,
            }

        # get sufficient things for posterior prediction
        # TODO: do we really want to do this in  the loop?
        if VVT_factor.shape[1] == Y.shape[1]:
            woodbury_vector = Cpsi1Vf  # == Cpsi1V
        else:
            raise ValueError(
                "var_dtc expected VVT_factor.shape[1] == Y.shape[1]; "
                f"got VVT_factor.shape={VVT_factor.shape}, Y.shape={Y.shape}"
            )
            psi1V = np.dot(Y.T * precision, psi1).T
            tmp, _ = dtrtrs(Lm, psi1V, lower=1, trans=0)
            tmp, _ = dpotrs(LB, tmp, lower=1)
            woodbury_vector, _ = dtrtrs(Lm, tmp, lower=1, trans=1)
        # Bi, _ = dpotri(LB, lower=1)
        # symmetrify(Bi)
        Bi = -dpotri(LB, lower=1)[0]
        diag.add(Bi, 1)

        woodbury_inv = backsub_both_sides(Lm, Bi)

        # construct a posterior object
        post = Posterior(
            woodbury_inv=woodbury_inv, woodbury_vector=woodbury_vector, K=Kmm, mean=None, cov=None, K_chol=Lm
        )
        return post, log_marginal, grad_dict


def _compute_dL_dpsi(
    num_inducing, num_data, output_dim, beta, Lm, VVT_factor, Cpsi1Vf, DBi_plus_BiPBi, psi1, het_noise, uncertain_inputs
):
    dL_dpsi0 = -0.5 * output_dim * (beta * np.ones([num_data, 1])).flatten()
    dL_dpsi1 = np.dot(VVT_factor, Cpsi1Vf.T)
    dL_dpsi2_beta = 0.5 * backsub_both_sides(Lm, output_dim * np.eye(num_inducing) - DBi_plus_BiPBi)
    if het_noise:
        if uncertain_inputs:
            dL_dpsi2 = beta[:, None] * dL_dpsi2_beta[None, :, :]
        else:
            dL_dpsi1 += 2.0 * np.dot(dL_dpsi2_beta, (psi1 * beta).T).T
            dL_dpsi2 = None
    else:
        dL_dpsi2 = beta * dL_dpsi2_beta
        if not uncertain_inputs:
            # subsume back into psi1 (==Kmn)
            dL_dpsi1 += 2.0 * np.dot(psi1, dL_dpsi2)
            dL_dpsi2 = None
    return dL_dpsi0, dL_dpsi1, dL_dpsi2


def _compute_dL_dR(
    likelihood,
    het_noise,
    uncertain_inputs,
    LB,
    _LBi_Lmi_psi1Vf,
    DBi_plus_BiPBi,
    Lm,
    A,
    psi0,
    psi1,
    beta,
    data_fit,
    num_data,
    output_dim,
    trYYT,
    Y,
    VVT_factr=None,
):
    # the partial derivative vector for the likelihood
    if likelihood.size == 0:
        # save computation here.
        dL_dR = None
    elif het_noise:
        if uncertain_inputs:
            raise NotImplementedError("heteroscedatic derivates with uncertain inputs not implemented")
        else:
            # from ...util.linalg import chol_inv
            # LBi = chol_inv(LB)
            LBi, _ = dtrtrs(LB, np.eye(LB.shape[0]))

            Lmi_psi1, nil = dtrtrs(Lm, psi1.T, lower=1, trans=0)
            _LBi_Lmi_psi1, _ = dtrtrs(LB, Lmi_psi1, lower=1, trans=0)
            dL_dR = -0.5 * beta + 0.5 * VVT_factr**2
            dL_dR += 0.5 * output_dim * (psi0 - np.sum(Lmi_psi1**2, 0))[:, None] * beta**2

            dL_dR += 0.5 * np.sum(mdot(LBi.T, LBi, Lmi_psi1) * Lmi_psi1, 0)[:, None] * beta**2

            dL_dR += -np.dot(_LBi_Lmi_psi1Vf.T, _LBi_Lmi_psi1).T * Y * beta**2
            dL_dR += 0.5 * np.dot(_LBi_Lmi_psi1Vf.T, _LBi_Lmi_psi1).T ** 2 * beta**2
    else:
        # likelihood is not heteroscedatic
        dL_dR = -0.5 * num_data * output_dim * beta + 0.5 * trYYT * beta**2
        dL_dR += 0.5 * output_dim * (psi0.sum() * beta**2 - np.trace(A) * beta)
        dL_dR += beta * (0.5 * np.sum(A * DBi_plus_BiPBi) - data_fit)
    return dL_dR


def _compute_log_marginal_likelihood(
    likelihood, num_data, output_dim, beta, het_noise, psi0, A, LB, trYYT, data_fit, Y
):
    # compute log marginal likelihood
    if het_noise:
        lik_1 = (
            -0.5 * num_data * output_dim * np.log(2.0 * np.pi)
            + 0.5 * output_dim * np.sum(np.log(beta))
            - 0.5 * np.sum(beta.ravel() * np.square(Y).sum(axis=-1))
        )
        lik_2 = -0.5 * output_dim * (np.sum(beta.flatten() * psi0) - np.trace(A))
    else:
        lik_1 = -0.5 * num_data * output_dim * (np.log(2.0 * np.pi) - np.log(beta)) - 0.5 * beta * trYYT
        lik_2 = -0.5 * output_dim * (np.sum(beta * psi0) - np.trace(A))
    lik_3 = -output_dim * (np.sum(np.log(np.diag(LB))))
    lik_4 = 0.5 * data_fit
    log_marginal = lik_1 + lik_2 + lik_3 + lik_4
    return log_marginal
