"""Introduction
^^^^^^^^^^^^

:py:class:`GPy.plotting` effectively extends models based on
:py:class:`GPy.core.gp.GP` (and other classes) by adding methods to
plot useful charts. ``matplotlib`` and ``plotly_offline`` are the working
backends. ``plotly`` / ``plotly_online`` still construct figures, but
:py:func:`show` no longer uploads to Chart Studio (see #1243).
The methods in :py:class:`GPy.plotting` (and
child classes :py:class:`GPy.plotting.gpy_plot` and
:py:class:`GPy.plotting.matplot_dep`) are not intended to be called
directly, but rather are 'injected' into other classes (notably
:py:class:`GPy.core.gp.GP`). Documentation describing plots is best
found associated with the model being plotted
e.g. :py:class:`GPy.core.gp.GP.plot_confidence`.

"""

# Copyright (c) 2014, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
current_lib = [None]

supported_libraries = ["matplotlib", "plotly", "plotly_online", "plotly_offline", "none"]
error_suggestion = "Please make sure you specify your plotting library in your configuration file (<User>/.config/GPy/user.cfg).\n\n[plotting]\nlibrary = <library>\n\nCurrently supported libraries: {}".format(
    ", ".join(supported_libraries)
)


def change_plotting_library(lib, **kwargs):
    try:
        # ===========================================================================
        # Load in your plotting library here and
        # save it under the name plotting_library!
        # This is hooking the library in
        # for the usage in GPy:
        if lib not in supported_libraries:
            raise ValueError(
                "Warning: Plotting library {} not recognized, currently supported libraries are: \n {}".format(
                    lib, ", ".join(supported_libraries)
                )
            )
        if lib == "matplotlib":
            import matplotlib
            from .matplot_dep.plot_definitions import MatplotlibPlots
            import warnings

            with warnings.catch_warnings():
                # GPy itself imports the deprecated viewers; only direct users should be warned.
                warnings.filterwarnings(
                    "ignore",
                    message=r"GPy\.plotting\.matplot_dep\.visualize is deprecated",
                    category=FutureWarning,
                )
                from .matplot_dep import visualize  # noqa: F401
            from .matplot_dep import (
                mapping_plots,
                priors_plots,
                ssgplvm,
                svig_plots,
                variational_plots,
                img_plots,
            )

            current_lib[0] = MatplotlibPlots()
        if lib in ["plotly", "plotly_online"]:
            import plotly
            from .plotly_dep.plot_definitions import PlotlyPlotsOnline

            current_lib[0] = PlotlyPlotsOnline(**kwargs)
        if lib == "plotly_offline":
            import plotly
            from .plotly_dep.plot_definitions import PlotlyPlotsOffline

            current_lib[0] = PlotlyPlotsOffline(**kwargs)
        if lib == "none":
            current_lib[0] = None
        inject_plotting()
        # ===========================================================================
    except (ImportError, NameError) as err:
        # Matplotlib/plotly stay optional extras; core `import GPy` must succeed (#1209).
        import warnings

        config.set("plotting", "library", "none")
        current_lib[0] = None
        warnings.warn(
            f"Plotting library '{lib}' is not available ({err}). "
            "Install with `pip install gpy[plotting]` (or plotly) to enable plots. "
            "Continuing without plotting.",
            ImportWarning,
            stacklevel=2,
        )


def inject_plotting():
    if current_lib[0] is not None:
        # Inject the plots into classes here:

        # Already converted to new style:
        from . import gpy_plot

        from ..core import GP

        GP.plot_data = gpy_plot.data_plots.plot_data
        GP.plot_data_error = gpy_plot.data_plots.plot_data_error
        GP.plot_errorbars_trainset = gpy_plot.data_plots.plot_errorbars_trainset
        GP.plot_mean = gpy_plot.gp_plots.plot_mean
        GP.plot_confidence = gpy_plot.gp_plots.plot_confidence
        GP.plot_density = gpy_plot.gp_plots.plot_density
        GP.plot_samples = gpy_plot.gp_plots.plot_samples
        GP.plot = gpy_plot.gp_plots.plot
        GP.plot_f = gpy_plot.gp_plots.plot_f
        GP.plot_latent = gpy_plot.gp_plots.plot_f
        GP.plot_noiseless = gpy_plot.gp_plots.plot_f
        GP.plot_magnification = gpy_plot.latent_plots.plot_magnification

        from ..models import StateSpace

        StateSpace.plot_data = gpy_plot.data_plots.plot_data
        StateSpace.plot_data_error = gpy_plot.data_plots.plot_data_error
        StateSpace.plot_errorbars_trainset = gpy_plot.data_plots.plot_errorbars_trainset
        StateSpace.plot_mean = gpy_plot.gp_plots.plot_mean
        StateSpace.plot_confidence = gpy_plot.gp_plots.plot_confidence
        StateSpace.plot_density = gpy_plot.gp_plots.plot_density
        StateSpace.plot_samples = gpy_plot.gp_plots.plot_samples
        StateSpace.plot = gpy_plot.gp_plots.plot
        StateSpace.plot_f = gpy_plot.gp_plots.plot_f
        StateSpace.plot_latent = gpy_plot.gp_plots.plot_f
        StateSpace.plot_noiseless = gpy_plot.gp_plots.plot_f

        from ..core import SparseGP

        SparseGP.plot_inducing = gpy_plot.data_plots.plot_inducing

        from ..models import GPLVM, BayesianGPLVM, bayesian_gplvm_minibatch, SSGPLVM, SSMRD

        GPLVM.plot_latent = gpy_plot.latent_plots.plot_latent
        GPLVM.plot_scatter = gpy_plot.latent_plots.plot_latent_scatter
        # Plain GPLVM has no inducing inputs (Z); use plot_latent / plot_scatter (#752).
        GPLVM.plot_steepest_gradient_map = gpy_plot.latent_plots.plot_steepest_gradient_map
        BayesianGPLVM.plot_latent = gpy_plot.latent_plots.plot_latent
        BayesianGPLVM.plot_scatter = gpy_plot.latent_plots.plot_latent_scatter
        BayesianGPLVM.plot_inducing = gpy_plot.latent_plots.plot_latent_inducing
        BayesianGPLVM.plot_steepest_gradient_map = gpy_plot.latent_plots.plot_steepest_gradient_map
        bayesian_gplvm_minibatch.BayesianGPLVMMiniBatch.plot_latent = gpy_plot.latent_plots.plot_latent
        bayesian_gplvm_minibatch.BayesianGPLVMMiniBatch.plot_scatter = gpy_plot.latent_plots.plot_latent_scatter
        bayesian_gplvm_minibatch.BayesianGPLVMMiniBatch.plot_inducing = gpy_plot.latent_plots.plot_latent_inducing
        bayesian_gplvm_minibatch.BayesianGPLVMMiniBatch.plot_steepest_gradient_map = (
            gpy_plot.latent_plots.plot_steepest_gradient_map
        )
        SSGPLVM.plot_latent = gpy_plot.latent_plots.plot_latent
        SSGPLVM.plot_scatter = gpy_plot.latent_plots.plot_latent_scatter
        SSGPLVM.plot_inducing = gpy_plot.latent_plots.plot_latent_inducing
        SSGPLVM.plot_steepest_gradient_map = gpy_plot.latent_plots.plot_steepest_gradient_map

        from ..models import TPRegression

        TPRegression.plot_data = gpy_plot.data_plots.plot_data
        TPRegression.plot = gpy_plot.gp_plots.plot
        TPRegression.plot_data_error = gpy_plot.data_plots.plot_data_error
        TPRegression.plot_errorbars_trainset = gpy_plot.data_plots.plot_errorbars_trainset
        TPRegression.plot_mean = gpy_plot.gp_plots.plot_mean
        TPRegression.plot_confidence = gpy_plot.gp_plots.plot_confidence
        TPRegression.plot_density = gpy_plot.gp_plots.plot_density
        TPRegression.plot_samples = gpy_plot.gp_plots.plot_samples
        TPRegression.plot_f = gpy_plot.gp_plots.plot_f
        TPRegression.plot_latent = gpy_plot.gp_plots.plot_f
        TPRegression.plot_noiseless = gpy_plot.gp_plots.plot_f

        from ..kern import Kern

        Kern.plot_covariance = gpy_plot.kernel_plots.plot_covariance

        def deprecate_plot(self, *args, **kwargs):
            from ..util.deprecation import warn_deprecated

            warn_deprecated("kern-plot")
            return self.plot_covariance(*args, **kwargs)

        Kern.plot = deprecate_plot
        Kern.plot_ARD = gpy_plot.kernel_plots.plot_ARD

        from ..inference.optimization import Optimizer

        Optimizer.plot = gpy_plot.inference_plots.plot_optimizer
        # Variational plot!


def plotting_library():
    if current_lib[0] is None:
        raise RuntimeError(f"No plotting library was loaded. \n{error_suggestion}")
    return current_lib[0]


def show(figure, **kwargs):
    """
    Show / draw what ``plot()`` / ``add_to_canvas()`` returned.

    For the matplotlib backend, *figure* may be:

    - a matplotlib ``Axes`` or ``Figure``, or
    - the plots ``dict`` returned by ``add_to_canvas()`` / ``model.plot()``
      (artists are used to resolve the underlying figure; see #920).

    kwargs are the plotting library specific options
    for showing/drawing a figure.
    """
    return plotting_library().show_canvas(figure, **kwargs)


from ..util.config import config, NoOptionError

try:
    lib = config.get("plotting", "library")
    change_plotting_library(lib)
except NoOptionError:
    print(f"No plotting library was specified in config file. \n{error_suggestion}")
