# ## Copyright (c) 2013, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np
from ..util.rng import as_rng
import itertools
import logging

from ..kern import Kern
from ..core.parameterization.variational import NormalPrior
from ..core.parameterization import Param
from ..inference.latent_function_inference.var_dtc import VarDTC
from ..inference.latent_function_inference import InferenceMethodList
from ..likelihoods import Gaussian
from ..util.initialization import initialize_latent
from ..models.bayesian_gplvm_minibatch import BayesianGPLVMMiniBatch


class MRD(BayesianGPLVMMiniBatch):
    """
    !WARNING: This is bleeding edge code and still in development.
    Functionality may change fundamentally during development!

    Apply MRD to all given datasets Y in Ylist.

    Y_i in [n x p_i]

    If Ylist is a dictionary, the keys of the dictionary are the names, and the
    values are the different datasets to compare.

    The samples n in the datasets need
    to match up, whereas the dimensionality p_d can differ.

    :param [array-like] Ylist: List of datasets to apply MRD on
    :param input_dim: latent dimensionality
    :type input_dim: int
    :param array-like X: mean of starting latent space q in [n x q]
    :param array-like X_variance: variance of starting latent space q in [n x q]
    :param initx: initialisation method for the latent space :

        * 'concat' - PCA on concatenation of all datasets
        * 'single' - Concatenation of PCA on datasets, respectively
        * 'random' - Random draw from a Normal(0,1)

    :type initx: ['concat'|'single'|'random']
    :param initz: initialisation method for inducing inputs
    :type initz: 'permute'|'random'
    :param num_inducing: number of inducing inputs to use
    :param Z: initial inducing inputs
    :param kernel: list of kernels or kernel to copy for each output
    :type kernel: [GPy.kernels.kernels] | GPy.kernels.kernels | None (default)
    :param :class:`~GPy.inference.latent_function_inference inference_method:
        InferenceMethodList of inferences, or one inference method for all
    :param :class:`~GPy.likelihoodss.likelihoods.likelihoods` likelihoods: the likelihoods to use
    :param str name: the name of this model
    :param [str] Ynames: the names for the datasets given, must be of equal length as Ylist or None
    :param bool|Norm normalizer: How to normalize the data?
    :param bool stochastic: Should this model be using stochastic gradient descent over the dimensions?
    :param bool|[bool] batchsize: either one batchsize for all, or one batchsize per dataset.
    """

    def __init__(
        self,
        Ylist,
        input_dim,
        X=None,
        X_variance=None,
        initx="PCA",
        initz="permute",
        num_inducing=10,
        Z=None,
        kernel=None,
        inference_method=None,
        likelihoods=None,
        name="mrd",
        Ynames=None,
        normalizer=False,
        stochastic=False,
        batchsize=10,
        rng=None,
    ):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.num_inducing = num_inducing

        if isinstance(Ylist, dict):
            Ynames, Ylist = zip(*Ylist.items(), strict=False)

        self.logger.debug("creating data arrays")
        from GPy.core.gp import _as_data_array

        self.Ylist = [_as_data_array(Y) for Y in Ylist]
        # The next line is a fix for Python 3. It replicates the python 2 behaviour from the above comprehension
        Y = Ylist[-1]

        if Ynames is None:
            self.logger.debug("creating Ynames")
            Ynames = [f"Y{i}" for i in range(len(Ylist))]
        self.names = Ynames
        assert len(self.names) == len(self.Ylist), "one name per dataset, or None if Ylist is a dict"

        if inference_method is None:
            self.inference_method = InferenceMethodList([VarDTC() for _ in range(len(self.Ylist))])
        else:
            assert isinstance(inference_method, InferenceMethodList), (
                f"please provide one inference method per Y in the list and provide it as InferenceMethodList, inference_method given: {inference_method}"
            )
            self.inference_method = inference_method

        if X is None:
            X, fracs = self._init_X(input_dim, initx, Ylist, rng=rng)
        else:
            fracs = [X.var(0)] * len(Ylist)

        if Z is None:
            Z = self._init_Z(initz, X, input_dim, rng=rng)
        self.Z = Param("inducing inputs", Z)
        self.num_inducing = self.Z.shape[0]  # ensure M==N if M>N

        # sort out the kernels
        self.logger.info("building kernels")
        if kernel is None:
            from ..kern import RBF

            kernels = [RBF(input_dim, ARD=1, lengthscale=1.0 / fracs[i]) for i in range(len(Ylist))]
        elif isinstance(kernel, Kern):
            kernels = []
            for _i in range(len(Ylist)):
                k = kernel.copy()
                kernels.append(k)
        else:
            assert len(kernel) == len(Ylist), "need one kernel per output"
            assert all([isinstance(k, Kern) for k in kernel]), "invalid kernel object detected!"
            kernels = kernel

        self.variational_prior = NormalPrior()
        # self.X = NormalPosterior(X, X_variance)

        if likelihoods is None:
            likelihoods = [Gaussian(name=f"Gaussian_noise_{i}") for i in range(len(Ylist))]
        else:
            likelihoods = likelihoods

        self.logger.info("adding X and Z")
        super(MRD, self).__init__(
            Y,
            input_dim,
            X=X,
            X_variance=X_variance,
            num_inducing=num_inducing,
            Z=self.Z,
            kernel=None,
            inference_method=self.inference_method,
            likelihood=Gaussian(),
            name="manifold relevance determination",
            normalizer=None,
            missing_data=False,
            stochastic=False,
            batchsize=1,
        )

        self._log_marginal_likelihood = 0

        self.unlink_parameter(self.likelihood)
        self.unlink_parameter(self.kern)

        if isinstance(batchsize, int):
            batchsize = itertools.repeat(batchsize)

        self.bgplvms = []

        for i, n, k, l, Y, im, bs in zip(
            itertools.count(), Ynames, kernels, likelihoods, Ylist, self.inference_method, batchsize
        ):
            assert Y.shape[0] == self.num_data, (
                "All datasets need to share the number of datapoints, and those have to correspond to one another"
            )
            md = np.isnan(Y).any()
            spgp = BayesianGPLVMMiniBatch(
                Y,
                input_dim,
                X,
                X_variance,
                Z=Z,
                kernel=k,
                likelihood=l,
                inference_method=im,
                name=n,
                normalizer=normalizer,
                missing_data=md,
                stochastic=stochastic,
                batchsize=bs,
            )
            # Count the shared q(X) KL once across V views: each child
            # contributes (1/V) of the KL so ∑_v L_v = ∑ VarDTC − KL.
            spgp.kl_factr = 1.0 / len(Ynames)
            # Rebind children onto the parent's shared X/Z. Because X and Z
            # are unlinked from the children, MRD._parameters_changed_notification
            # propagates direct X/Z updates (and updates into fixed child views)
            # down to each child so child VarDTC terms stay in sync.
            spgp.unlink_parameter(spgp.Z)
            spgp.unlink_parameter(spgp.X)
            del spgp.Z
            del spgp.X
            spgp.Z = self.Z
            spgp.X = self.X
            self.link_parameter(spgp, i + 2)
            self.bgplvms.append(spgp)

        b = self.bgplvms[0]
        self.posterior = b.posterior
        self.kern = b.kern
        self.likelihood = b.likelihood

        self.logger.info("init done")

    def _parameters_changed_notification(self, me, which=None):
        """
        Propagate direct updates of shared ``X`` / ``Z`` (or updates when a
        child view is completely fixed) to every child view before summing
        their log marginal likelihoods and gradients.
        """
        if hasattr(self, "bgplvms"):
            if which is self or which is None:
                for b in self.bgplvms:
                    if b.is_fixed:
                        b.parameters_changed()
            else:
                # Determine whether the changed parameter belongs to a child view.
                # If not (e.g. shared self.X, self.X.mean, self.X.variance, or self.Z),
                # every child view must recompute its VarDTC bound and gradients.
                p = which
                in_child = False
                while p is not None and p is not self:
                    if any(p is b for b in self.bgplvms):
                        in_child = True
                        break
                    p = getattr(p, "_parent_", None)
                if not in_child:
                    for b in self.bgplvms:
                        b.parameters_changed()
        super(MRD, self)._parameters_changed_notification(me, which)

    def parameters_changed(self):
        self._log_marginal_likelihood = 0
        self.Z.gradient[:] = 0.0
        self.X.gradient[:] = 0.0
        for b, i in zip(self.bgplvms, self.inference_method, strict=False):
            self._log_marginal_likelihood += b._log_marginal_likelihood

            self.logger.info(f"working on im <{hex(id(i))}>")
            self.Z.gradient[:] += b._Zgrad  # b.Z.gradient  # full_values['Zgrad']

            # grad_dict = b.full_values

            if self.has_uncertain_inputs():
                self.X.gradient += b._Xgrad
            else:
                self.X.gradient += b._Xgrad

        # if self.has_uncertain_inputs():
        #    # update for the KL divergence
        #    self.variational_prior.update_gradients_KL(self.X)
        #    self._log_marginal_likelihood -= self.variational_prior.KL_divergence(self.X)
        #    pass

    def log_likelihood(self):
        return self._log_marginal_likelihood

    def _init_X(self, input_dim, init="PCA", Ylist=None, rng=None):
        rng_gen = as_rng(rng)
        if Ylist is None:
            Ylist = self.Ylist
        if init in "PCA_concat":
            X, fracs = initialize_latent("PCA", input_dim, np.hstack(Ylist), rng=rng)
            fracs = [fracs] * len(Ylist)
        elif init in "PCA_single":
            X = np.zeros((Ylist[0].shape[0], input_dim))
            fracs = np.empty((len(Ylist), input_dim))
            for qs, Y in zip(np.array_split(np.arange(input_dim), len(Ylist)), Ylist, strict=False):
                x, frcs = initialize_latent("PCA", len(qs), Y, rng=rng)
                X[:, qs] = x
                fracs[:, qs] = frcs
        else:  # init == 'random':
            X = rng_gen.standard_normal(size=(Ylist[0].shape[0], input_dim))
            fracs = X.var(0)
            fracs = [fracs] * len(Ylist)
        X -= X.mean()
        X /= X.std()
        return X, fracs

    def _init_Z(self, init, X, input_dim, rng=None):
        rng_gen = as_rng(rng)
        if init in "permute":
            Z = rng_gen.permutation(X.copy())[: self.num_inducing]
        elif init in "random":
            Z = rng_gen.standard_normal(size=(self.num_inducing, input_dim)) * X.var()
        return Z

    def predict(self, Xnew, full_cov=False, Y_metadata=None, kern=None, Yindex=0):
        """
        Prediction for data set Yindex[default=0].
        This predicts the output mean and variance for the dataset given in Ylist[Yindex]
        """
        b = self.bgplvms[Yindex]
        self.posterior = b.posterior
        self.kern = b.kern
        self.likelihood = b.likelihood
        return super(MRD, self).predict(Xnew, full_cov, Y_metadata, kern)

    # ===============================================================================
    # TODO: Predict! Maybe even change to several bgplvms, which share an X?
    # ===============================================================================
    #     def plot_predict(self, fignum=None, ax=None, sharex=False, sharey=False, **kwargs):
    #         fig = self._handle_plotting(fignum,
    #                                     ax,
    #                                     lambda i, g, ax: ax.imshow(g.predict(g.X)[0], **kwargs),
    #                                     sharex=sharex, sharey=sharey)
    #         return fig

    def plot_scales(self, titles=None, fig_kwargs=None, **kwargs):
        """
        Plot input sensitivity for all datasets, to see which input dimensions are
        significant for which dataset.

        :param titles: titles for axes of datasets

        kwargs go into plot_ARD for each kernel.
        """
        from ..plotting import plotting_library as pl

        if fig_kwargs is None:
            fig_kwargs = {}
        if titles is None:
            titles = [rf"${name}$" for name in self.names]

        M = len(self.bgplvms)
        fig = pl().figure(rows=1, cols=M, **fig_kwargs)
        for c in range(M):
            canvas = self.bgplvms[c].kern.plot_ARD(title=titles[c], figure=fig, col=c + 1, **kwargs)
        return canvas

    def plot_latent(
        self,
        labels=None,
        which_indices=None,
        resolution=60,
        legend=True,
        plot_limits=None,
        updates=False,
        kern=None,
        marker="<>^vsd",
        num_samples=1000,
        projection="2d",
        predict_kwargs=None,
        scatter_kwargs=None,
        **imshow_kwargs,
    ):
        """
        see plotting.matplot_dep.dim_reduction_plots.plot_latent
        if predict_kwargs is None, will plot latent spaces for 0th dataset (and kernel), otherwise give
        predict_kwargs=dict(Yindex='index') for plotting only the latent space of dataset with 'index'.
        """
        from ..plotting.gpy_plot.latent_plots import plot_latent

        if predict_kwargs is None:
            predict_kwargs = {}
        if "Yindex" not in predict_kwargs:
            predict_kwargs["Yindex"] = 0

        Yindex = predict_kwargs["Yindex"]

        self.kern = self.bgplvms[Yindex].kern
        self.likelihood = self.bgplvms[Yindex].likelihood

        return plot_latent(
            self,
            labels,
            which_indices,
            resolution,
            legend,
            plot_limits,
            updates,
            kern,
            marker,
            num_samples,
            projection,
            scatter_kwargs,
        )

    def __getstate__(self):
        state = super(MRD, self).__getstate__()
        if "kern" in state:
            del state["kern"]
        if "likelihood" in state:
            del state["likelihood"]
        return state

    def __setstate__(self, state):
        # TODO:
        super(MRD, self).__setstate__(state)
        self.kern = self.bgplvms[0].kern
        self.likelihood = self.bgplvms[0].likelihood
        self.parameters_changed()

    def factorize_space(self, threshold=0.005, printOut=False, views=None):
        """
        Given a trained MRD model, this function looks at the optimized ARD weights (lengthscales)
        and decides which part of the latent space is shared across views or private, according to a threshold.
        The threshold is applied after all weights are normalized so that the maximum value is 1.
        """
        M = len(self.bgplvms)
        if views is None:
            # There are some small modifications needed to make this work for M > 2 (currently the code
            # takes account of this, but it's not right there)
            if M != 2:
                raise NotImplementedError("Not implemented for M > 2")
            obsMod = [0]
            infMod = 1
        else:
            obsMod = views[0]
            infMod = views[1]

        scObs = [None] * len(obsMod)
        for i in range(0, len(obsMod)):
            # WARNING: the [0] in the end assumes that the ARD kernel (if there's addition) is the 1st one
            scObs[i] = np.atleast_2d(self.bgplvms[obsMod[i]].kern.input_sensitivity(summarize=False))[0]
            # Normalise to have max 1
            scObs[i] /= np.max(scObs[i])
        scInf = np.atleast_2d(self.bgplvms[infMod].kern.input_sensitivity(summarize=False))[0]
        scInf /= np.max(scInf)

        retainedScales = [None] * (len(obsMod) + 1)
        for i in range(0, len(obsMod)):
            retainedScales[obsMod[i]] = np.where(scObs[i] > threshold)[0]
        retainedScales[infMod] = np.where(scInf > threshold)[0]

        for i in range(len(retainedScales)):
            retainedScales[i] = [k for k in retainedScales[i]]  # Transform array to list

        sharedDims = set(retainedScales[obsMod[0]]).intersection(set(retainedScales[infMod]))
        for i in range(1, len(obsMod)):
            sharedDims = sharedDims.intersection(set(retainedScales[obsMod[i]]))
        privateDims = [None] * M
        for i in range(0, len(retainedScales)):
            privateDims[i] = set(retainedScales[i]).difference(sharedDims)
            privateDims[i] = [k for k in privateDims[i]]  # Transform set to list
        sharedDims = [k for k in sharedDims]  # Transform set to list

        sharedDims.sort()
        for i in range(len(privateDims)):
            privateDims[i].sort()

        if printOut:
            print("# Shared dimensions: " + str(sharedDims))
            for i in range(len(retainedScales)):
                print("# Private dimensions model " + str(i) + ":" + str(privateDims[i]))

        return sharedDims, privateDims
