# Copyright (c) 2012-2014 The GPy authors (see AUTHORS.txt)
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np
from . import bernoulli_ops, link_functions
from .likelihood import Likelihood


class Bernoulli(Likelihood):
    """
    Bernoulli likelihood

    .. math::
        p(y_{i}|\\lambda(f_{i})) = \\lambda(f_{i})^{y_{i}}(1-f_{i})^{1-y_{i}}

    .. Note::
        Y takes values in either {-1, 1} or {0, 1}.
        link function should have the domain [0, 1], e.g. probit (default) or Heaviside

    .. See also::
        likelihood.py, for the parent class
    """

    def __init__(self, gp_link=None):
        if gp_link is None:
            gp_link = link_functions.Probit()

        super(Bernoulli, self).__init__(gp_link, "Bernoulli")

        if isinstance(gp_link, (link_functions.Heaviside, link_functions.Probit)):
            self.log_concave = True

    def to_dict(self):
        """
        Convert the object into a json serializable dictionary.

        Note: It uses the private method _save_to_input_dict of the parent.

        :return dict: json serializable dictionary containing the needed information to instantiate the object
        """

        input_dict = super(Bernoulli, self)._save_to_input_dict()
        input_dict["class"] = "GPy.likelihoods.Bernoulli"
        return input_dict

    def _preprocess_values(self, Y):
        """
        Check if the values of the observations correspond to the values
        assumed by the likelihood function.

        ..Note:: Binary classification algorithm works better with classes {-1, 1}
        """
        Y_prep = Y.copy()
        Y1 = Y[Y.flatten() == 1].size
        Y2 = Y[Y.flatten() == 0].size
        assert Y.size == Y1 + Y2, "Bernoulli likelihood is meant to be used only with outputs in {0, 1}."
        Y_prep[Y.flatten() == 0] = -1
        return Y_prep

    def moments_match_ep(self, Y_i, tau_i, v_i, Y_metadata_i=None):
        """
        Moments match of the marginal approximation in EP algorithm

        :param i: number of observation (int)
        :param tau_i: precision of the cavity distribution (float)
        :param v_i: mean/variance of the cavity distribution (float)
        """
        if Y_i == 1:
            sign = 1.0
        elif Y_i == 0 or Y_i == -1:
            sign = -1
        else:
            raise ValueError("bad value for Bernoulli observation (0, 1)")
        if isinstance(self.gp_link, link_functions.Probit):
            Z_hat, mu_hat, sigma2_hat = bernoulli_ops.moments_match_ep_probit(sign, tau_i, v_i)
        elif isinstance(self.gp_link, link_functions.Heaviside):
            Z_hat, mu_hat, sigma2_hat = bernoulli_ops.moments_match_ep_heaviside(sign, tau_i, v_i)
        else:
            # TODO: do we want to revert to numerical quadrature here?
            raise ValueError(f"Exact moment matching not available for link {self.gp_link.__name__}")

        return Z_hat, mu_hat, sigma2_hat

    def variational_expectations(self, Y, m, v, gh_points=None, Y_metadata=None):
        if isinstance(self.gp_link, link_functions.Probit):
            if gh_points is None:
                gh_x, gh_w = self._gh_points()
            else:
                gh_x, gh_w = gh_points

            gh_w = gh_w / np.sqrt(np.pi)
            shape = m.shape
            m, v, Y = m.flatten(), v.flatten(), Y.flatten()
            F, dF_dm, dF_dv = bernoulli_ops.variational_expectations_probit(Y, m, v, gh_x, gh_w)
            return F.reshape(*shape), dF_dm.reshape(*shape), dF_dv.reshape(*shape), None
        else:
            raise NotImplementedError

    def predictive_mean(self, mu, variance, Y_metadata=None):
        if isinstance(self.gp_link, link_functions.Probit):
            return bernoulli_ops.predictive_mean_probit(mu, variance)

        elif isinstance(self.gp_link, link_functions.Heaviside):
            return bernoulli_ops.predictive_mean_heaviside(mu, variance)

        else:
            raise NotImplementedError

    def predictive_variance(self, mu, variance, pred_mean, Y_metadata=None):
        if isinstance(self.gp_link, link_functions.Heaviside):
            return 0.0
        else:
            return np.nan

    def pdf_link(self, inv_link_f, y, Y_metadata=None):
        """
        Likelihood function given inverse link of f.

        .. math::
            p(y_{i}|\\lambda(f_{i})) = \\lambda(f_{i})^{y_{i}}(1-f_{i})^{1-y_{i}}

        :param inv_link_f: latent variables inverse link of f.
        :type inv_link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in bernoulli
        :returns: likelihood evaluated for this point
        :rtype: float

        .. Note:
            Each y_i must be in {0, 1}
        """
        # objective = (inv_link_f**y) * ((1.-inv_link_f)**(1.-y))
        return np.where(y == 1, inv_link_f, 1.0 - inv_link_f)

    def logpdf(self, f, y, Y_metadata=None):
        """Log likelihood in latent space (Probit: log Φ via log_ndtr)."""
        if isinstance(self.gp_link, link_functions.Probit):
            return bernoulli_ops.logpdf_probit(f, y)
        return super(Bernoulli, self).logpdf(f, y, Y_metadata=Y_metadata)

    def dlogpdf_df(self, f, y, Y_metadata=None):
        """d/df log p(y|f). Probit: ±φ(z)/Φ(z) with z = ±f."""
        if isinstance(self.gp_link, link_functions.Probit):
            return bernoulli_ops.dlogpdf_df_probit(f, y)
        return super(Bernoulli, self).dlogpdf_df(f, y, Y_metadata=Y_metadata)

    def d2logpdf_df2(self, f, y, Y_metadata=None):
        if isinstance(self.gp_link, link_functions.Probit):
            return bernoulli_ops.d2logpdf_df2_probit(f, y)
        return super(Bernoulli, self).d2logpdf_df2(f, y, Y_metadata=Y_metadata)

    def d3logpdf_df3(self, f, y, Y_metadata=None):
        if isinstance(self.gp_link, link_functions.Probit):
            return bernoulli_ops.d3logpdf_df3_probit(f, y)
        return super(Bernoulli, self).d3logpdf_df3(f, y, Y_metadata=Y_metadata)

    def logpdf_link(self, inv_link_f, y, Y_metadata=None):
        """
        Log Likelihood function given inverse link of f.

        .. math::
            \\ln p(y_{i}|\\lambda(f_{i})) = y_{i}\\log\\lambda(f_{i}) + (1-y_{i})\\log (1-f_{i})

        :param inv_link_f: latent variables inverse link of f.
        :type inv_link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in bernoulli
        :returns: log likelihood evaluated at points inverse link of f.
        :rtype: float
        """
        # Prefer logpdf(f) for Probit; keep a stable link-space fallback for other links.
        with np.errstate(divide="ignore"):
            return bernoulli_ops.logpdf_link(inv_link_f, y)

    def dlogpdf_dlink(self, inv_link_f, y, Y_metadata=None):
        """
        Gradient of the pdf at y, given inverse link of f w.r.t inverse link of f.

        .. math::
            \\frac{d\\ln p(y_{i}|\\lambda(f_{i}))}{d\\lambda(f)} = \\frac{y_{i}}{\\lambda(f_{i})} - \\frac{(1 - y_{i})}{(1 - \\lambda(f_{i}))}

        :param inv_link_f: latent variables inverse link of f.
        :type inv_link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in bernoulli
        :returns: gradient of log likelihood evaluated at points inverse link of f.
        :rtype: Nx1 array
        """
        return bernoulli_ops.dlogpdf_dlink(inv_link_f, y)

    def d2logpdf_dlink2(self, inv_link_f, y, Y_metadata=None):
        """
        Hessian at y, given inv_link_f, w.r.t inv_link_f the hessian will be 0 unless i == j
        i.e. second derivative logpdf at y given inverse link of f_i and inverse link of f_j  w.r.t inverse link of f_i and inverse link of f_j.


        .. math::
            \\frac{d^{2}\\ln p(y_{i}|\\lambda(f_{i}))}{d\\lambda(f)^{2}} = \\frac{-y_{i}}{\\lambda(f)^{2}} - \\frac{(1-y_{i})}{(1-\\lambda(f))^{2}}

        :param inv_link_f: latent variables inverse link of f.
        :type inv_link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in bernoulli
        :returns: Diagonal of log hessian matrix (second derivative of log likelihood evaluated at points inverse link of f.
        :rtype: Nx1 array

        .. Note::
            Will return diagonal of hessian, since every where else it is 0, as the likelihood factorizes over cases
            (the distribution for y_i depends only on inverse link of f_i not on inverse link of f_(j!=i)
        """
        ret = bernoulli_ops.d2logpdf_dlink2(inv_link_f, y)
        if np.any(np.isinf(ret)):
            raise FloatingPointError("Inf values in Bernoulli d2log_pdf")
        return ret

    def d3logpdf_dlink3(self, inv_link_f, y, Y_metadata=None):
        """
        Third order derivative log-likelihood function at y given inverse link of f w.r.t inverse link of f

        .. math::
            \\frac{d^{3} \\ln p(y_{i}|\\lambda(f_{i}))}{d^{3}\\lambda(f)} = \\frac{2y_{i}}{\\lambda(f)^{3}} - \\frac{2(1-y_{i}}{(1-\\lambda(f))^{3}}

        :param inv_link_f: latent variables passed through inverse link of f.
        :type inv_link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in bernoulli
        :returns: third derivative of log likelihood evaluated at points inverse_link(f)
        :rtype: Nx1 array
        """
        assert np.atleast_1d(inv_link_f).shape == np.atleast_1d(y).shape
        return bernoulli_ops.d3logpdf_dlink3(inv_link_f, y)

    def predictive_quantiles(self, mu, var, quantiles, Y_metadata=None):
        """
        Get the "quantiles" of the binary labels (Bernoulli draws). all the
        quantiles must be either 0 or 1, since those are the only values the
        draw can take!
        """
        p = self.predictive_mean(mu, var)
        return [np.asarray(p > (q / 100.0), dtype=np.int32) for q in quantiles]

    def samples(self, gp, Y_metadata=None, rng=None):
        """
        Returns a set of samples of observations based on a given value of the latent variable.

        :param gp: latent variable
        """
        from ..util.rng import as_rng

        orig_shape = gp.shape
        gp = gp.flatten()
        ns = np.ones_like(gp, dtype=int)
        Ysim = as_rng(rng).binomial(ns, self.gp_link.transf(gp))
        return Ysim.reshape(orig_shape)

    def exact_inference_gradients(self, dL_dKdiag, Y_metadata=None):
        return np.zeros(self.size)
