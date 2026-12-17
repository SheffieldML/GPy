# Copyright (c) 2012-2014, GPy authors (see AUTHORS.txt).
# Licensed under the BSD 3-clause license (see LICENSE.txt)
from .parameterization.parameterized import Parameterized
from .parameterization.parameter_tree import _TIE_ALIASES
import multiprocessing as mp
import numpy as np
from numpy.linalg import LinAlgError


def _opt_wrapper(args):
    model, kwargs = args
    return model.optimize(**kwargs)


class Model(Parameterized):
    #: Frozen JSON ``to_dict`` / ``from_dict`` schema version (CIP-0010 Workstream D).
    #: Increment only on breaking structural changes to the serialized dictionary.
    SCHEMA_VERSION = 1

    _fail_count = 0  # Count of failed optimization steps (see objective)
    _allowed_failures = 10  # number of allowed failures

    def __init__(self, name):
        super(Model, self).__init__(name)
        self.optimization_runs = []
        self.sampling_runs = []
        self.preferred_optimizer = "lbfgsb"
        self.obj_grads = None

    def bump_cache_version(self):
        """CIP-000F Stage 3: invalidate Cache_this entries for this model."""
        self._cache_version = getattr(self, "_cache_version", 0) + 1
        cache = getattr(self, "cache", None)
        if cache is not None and hasattr(cache, "reset"):
            cache.reset()

    def optimize(
        self,
        optimizer=None,
        start=None,
        messages=False,
        max_iters=1000,
        ipython_notebook=True,
        clear_after_finish=False,
        **kwargs,
    ):
        """
        Optimize the model using self.log_likelihood and self.log_likelihood_gradient,
        as well as self.priors.

        CIP-000F Stage 1: dispatch uses GPy-owned ``GPy.inference.optimization``
        wrappers rather than ``paramz.optimization``.

        :param max_iters: maximum number of function evaluations
        :type max_iters: int
        :param messages: whether to display during optimisation
        :type messages: bool
        :param optimizer: which optimizer to use (defaults to self.preferred_optimizer)
        :type optimizer: string
        """
        from GPy.inference import optimization
        from GPy.inference.optimization.verbose_optimization import VerboseOptimization

        if self.is_fixed or self.size == 0:
            print("nothing to optimize")
            return

        if not self.update_model():
            print("updates were off, setting updates on again")
            self.update_model(True)

        if start is None:
            start = self.optimizer_array

        if optimizer is None:
            optimizer = self.preferred_optimizer

        if isinstance(optimizer, optimization.Optimizer):
            opt = optimizer
            opt.model = self
        else:
            optimizer = optimization.get_optimizer(optimizer)
            opt = optimizer(max_iters=max_iters, **kwargs)

        with VerboseOptimization(
            self,
            opt,
            maxiters=max_iters,
            verbose=messages,
            ipython_notebook=ipython_notebook,
            clear_after_finish=clear_after_finish,
        ) as progress:
            f_fp, f, fp = self._objective_grads, self._objective, self._grads
            if progress.verbose:
                f_fp, f, fp = progress.reporting(f_fp), progress.reporting(f), progress.reporting(fp)
            opt.run(start, f_fp=f_fp, f=f, fp=fp)

        self.optimizer_array = opt.x_opt
        self.optimization_runs.append(opt)
        return opt

    def optimize_restarts(
        self,
        num_restarts=10,
        robust=False,
        verbose=True,
        parallel=False,
        num_processes=None,
        rng=None,
        **kwargs,
    ):
        r"""
        Perform random restarts of the model, and set the model to the best
        seen solution.

        If the robust flag is set, exceptions raised during optimizations will
        be handled silently.  If _all_ runs fail, the model is reset to the
        existing parameter values.

        \*\*kwargs are passed to the optimizer.

        :param num_restarts: number of restarts to use (default 10)
        :type num_restarts: int
        :param robust: whether to handle exceptions silently or not (default False)
        :type robust: bool
        :param parallel: whether to run each restart as a separate process
        :type parallel: bool
        :param num_processes: number of workers in the multiprocessing pool
        :type num_processes: int
        """
        initial_length = len(self.optimization_runs)
        initial_parameters = self.optimizer_array.copy()
        if rng is not None:
            from ..util.rng import as_rng

            r = as_rng(rng)
        else:
            r = None

        if parallel:  # pragma: no cover
            try:
                pool = mp.Pool(processes=num_processes)
                obs = [self.copy() for i in range(num_restarts)]
                [obs[i].randomize(rng=r) for i in range(num_restarts - 1)]
                jobs = pool.map(_opt_wrapper, [(o, kwargs) for o in obs])
                pool.close()
                pool.join()
            except KeyboardInterrupt:
                print("Ctrl+c received, terminating and joining pool.")
                pool.terminate()
                pool.join()

        for i in range(num_restarts):
            try:
                if not parallel:
                    if i > 0:
                        self.randomize(rng=r)
                    self.optimize(**kwargs)
                else:  # pragma: no cover
                    self.optimization_runs.append(jobs[i])

                if verbose:
                    print(f"Optimization restart {i + 1}/{num_restarts}, f = {self.optimization_runs[-1].f_opt}")
            except Exception as e:
                if robust:
                    print(f"Warning - optimization restart {i + 1}/{num_restarts} failed")
                else:
                    raise e

        if len(self.optimization_runs) > initial_length:
            i = np.argmin([o.f_opt for o in self.optimization_runs[initial_length:]])
            self.optimizer_array = self.optimization_runs[initial_length + i].x_opt
        else:
            self.optimizer_array = initial_parameters
        return self.optimization_runs

    def tie_to(self, name, target):
        """Tie parameter ``name`` to ``target``: both then share one value.

        Names are relative to this model, for example ``'rbf.variance'``. The
        tied parameters must have the same shape, transform and constraints, and
        they must not be on the same tie already. The member takes its target's
        current value. The optimiser then sees one entry for the group, and a
        prior on the group is counted once.
        """
        self._edit_ties(lambda tree: tree.tie_to(self._qualified(name), self._qualified(target)))

    def untie(self, name):
        """Remove the tie that makes parameter ``name`` a member, keeping its current value.

        Parameters that other ties point at must be untied first.
        """
        self._edit_ties(lambda tree: tree.untie(self._qualified(name)))

    def fix(self, *args, **kwargs):
        """Fix parameters: ``fix()`` fixes the model, as in paramz.

        ``fix(name, indices=None)`` fixes the named parameter, and every parameter
        tied to it, at ``indices`` (all entries by default).
        """
        if args and isinstance(args[0], str):
            return self._set_named_fixed(args[0], kwargs.pop("indices", None), True)
        return super().fix(*args, **kwargs)

    def unfix(self, *args, **kwargs):
        """Unfix parameters: ``unfix()`` unfixes the model, as in paramz.

        ``unfix(name, indices=None)`` unfixes the named parameter, and every
        parameter tied to it, at ``indices``.
        """
        if args and isinstance(args[0], str):
            return self._set_named_fixed(args[0], kwargs.pop("indices", None), False)
        return super().unfix(*args, **kwargs)

    def _save_to_input_dict(self):
        """
        It is used by the public method to_dict to create json serializable dictionary.
        """
        input_dict = {}
        input_dict["schema_version"] = self.SCHEMA_VERSION
        input_dict["name"] = self.name
        if self._has_ties():
            # Tied member -> owner, with full names, as the tree stores them.
            input_dict["tied_parameters"] = dict(self.__dict__[_TIE_ALIASES])
        return input_dict

    def to_dict(self):
        raise NotImplementedError

    @staticmethod
    def from_dict(input_dict, data=None):
        """
        Instantiate an object of a derived class using the information
        in input_dict (built by the to_dict method of the derived class).
        More specifically, after reading the derived class from input_dict,
        it calls the method _build_from_input_dict of the derived class.
        Note: This method should not be overrided in the derived class. In case
        it is needed, please override _build_from_input_dict instate.

        :param dict input_dict: Dictionary with all the information needed to
           instantiate the object.
        """
        import copy

        input_dict = copy.deepcopy(input_dict)
        schema_version = input_dict.pop("schema_version", None)
        if schema_version is not None and (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version < 1
            or schema_version > Model.SCHEMA_VERSION
        ):
            raise ValueError(
                f"Unsupported GPy model dict schema_version={schema_version!r}; "
                f"this GPy supports versions 1..{Model.SCHEMA_VERSION}."
            )
        model_class = input_dict.pop("class")
        input_dict["name"] = str(input_dict["name"])
        from ..util.serialization import resolve_gpy_class

        ties = input_dict.pop("tied_parameters", None)
        model_class = resolve_gpy_class(model_class, Model)
        model = model_class._build_from_input_dict(input_dict, data)
        for member, owner in (ties or {}).items():
            # Each tie is re-applied in saved order; the owner is never itself a member.
            model._edit_ties(lambda tree, member=member, owner=owner: tree.tie_to(member, owner))
        return model

    @staticmethod
    def _build_from_input_dict(model_class, input_dict, data=None):
        """
        This method is used by the public method from_dict to build an object
        of class model_class using the information contained in input_dict.
        Note: This method is often overrided in the derived class to deal with
        any pre-processing of the parameters in input_dict before calling the
        constructor of the object.

        :param str model_class: Class of the object to build.
        :param dict input_dict: Extra information needed by the constructor of model_class.
        """
        return model_class(**input_dict)

    def save_model(self, output_filename, compress=True, save_data=True):
        raise NotImplementedError

    def _save_model(self, output_filename, compress=True, save_data=True):
        import json

        output_dict = self.to_dict(save_data)
        if compress:
            import gzip

            with gzip.GzipFile(output_filename + ".zip", "w") as outfile:
                json_str = json.dumps(output_dict)
                json_bytes = json_str.encode("utf-8")
                outfile.write(json_bytes)
        else:
            with open(output_filename + ".json", "w") as outfile:
                json.dump(output_dict, outfile)

    @staticmethod
    def load_model(output_filename, data=None):
        compress = output_filename.split(".")[-1] == "zip"
        import json

        if compress:
            import gzip

            with gzip.GzipFile(output_filename, "r") as json_data:
                json_bytes = json_data.read()
                json_str = json_bytes.decode("utf-8")
                output_dict = json.loads(json_str)
        else:
            with open(output_filename) as json_data:
                output_dict = json.load(json_data)
        import GPy

        return GPy.core.model.Model.from_dict(output_dict, data)

    def log_likelihood(self):
        raise NotImplementedError("this needs to be implemented to use the model class")

    def _log_likelihood_gradients(self):
        return self.gradient  # .copy()

    def objective_function(self):
        """
        The objective function for the given algorithm.

        This function is the true objective, which wants to be minimized.
        Note that all parameters are already set and in place, so you just need
        to return the objective function here.

        For probabilistic models this is the negative log_likelihood
        (including the MAP prior), so we return it here. If your model is not
        probabilistic, just return your objective to minimize here!
        """
        return -np.asarray(self.log_likelihood()).item() - self.log_prior()

    def objective_function_gradients(self):
        """
        The gradients for the objective function for the given algorithm.
        The gradients are w.r.t. the *negative* objective function, as
        this framework works with *negative* log-likelihoods as a default.

        You can find the gradient for the parameters in self.gradient at all times.
        This is the place, where gradients get stored for parameters.

        This function is the true objective, which wants to be minimized.
        Note that all parameters are already set and in place, so you just need
        to return the gradient here.

        For probabilistic models this is the gradient of the negative log_likelihood
        (including the MAP prior), so we return it here. If your model is not
        probabilistic, just return your *negative* gradient here!
        """
        return -(self._log_likelihood_gradients() + self._log_prior_gradients())

    def _grads(self, x):
        """
        Gets the gradients from the likelihood and the priors.

        Failures are handled robustly. The algorithm will try several times to
        return the gradients, and will raise the original exception if
        the objective cannot be computed.

        :param x: the parameters of the model.
        :type x: np.array
        """
        try:
            self.optimizer_array = x
            self.obj_grads = self._transform_gradients(self.objective_function_gradients())
            self._fail_count = 0
        except (LinAlgError, ZeroDivisionError, ValueError):  # pragma: no cover
            if self._fail_count >= self._allowed_failures:
                raise
            self._fail_count += 1
            self.obj_grads = np.clip(self._transform_gradients(self.objective_function_gradients()), -1e100, 1e100)
        return self.obj_grads

    def _objective(self, x):
        """
        The objective function passed to the optimizer. It combines
        the likelihood and the priors.

        Failures are handled robustly. The algorithm will try several times to
        return the objective, and will raise the original exception if
        the objective cannot be computed.

        :param x: the parameters of the model.
        :parameter type: np.array
        """
        try:
            self.optimizer_array = x
            obj = self.objective_function()
            self._fail_count = 0
        except (LinAlgError, ZeroDivisionError, ValueError):  # pragma: no cover
            if self._fail_count >= self._allowed_failures:
                raise
            self._fail_count += 1
            return np.inf
        return obj

    def _objective_grads(self, x):
        try:
            self.optimizer_array = x
            obj_f, self.obj_grads = (
                self.objective_function(),
                self._transform_gradients(self.objective_function_gradients()),
            )
            self._fail_count = 0
        except (LinAlgError, ZeroDivisionError, ValueError):  # pragma: no cover
            if self._fail_count >= self._allowed_failures:
                raise
            self._fail_count += 1
            obj_f = np.inf
            self.obj_grads = np.clip(self._transform_gradients(self.objective_function_gradients()), -1e10, 1e10)
        return obj_f, self.obj_grads

    def _checkgrad(self, target_param=None, verbose=False, step=1e-6, tolerance=1e-3, df_tolerance=1e-12):
        """
        Check the gradient of the model by comparing to a numerical
        estimate.  If the verbose flag is passed, individual
        components are tested (and printed).
        """
        if not self._model_initialized_:
            import warnings

            warnings.warn(
                "This model has not been initialized, try model.inititialize_model()", RuntimeWarning, stacklevel=2
            )
            return False

        x = self.optimizer_array.copy()

        if not verbose:
            if target_param is None or target_param is self:
                transformed_index = np.arange(len(x))
            else:
                transformed_index = self._raveled_index_for_transformed(target_param)

                if transformed_index.size == 0:
                    print("No free parameters to check")
                    return True

            dx = np.zeros(x.shape)
            dx[transformed_index] = step * (
                np.sign(np.random.uniform(-1, 1, transformed_index.size)) if transformed_index.size != 2 else 1.0
            )

            f1 = self._objective(x + dx)
            f2 = self._objective(x - dx)
            gradient = self._grads(x)

            dx = dx[transformed_index]
            gradient = gradient[transformed_index]

            denominator = 2 * np.dot(dx, gradient)
            global_ratio = (f1 - f2) / np.where(denominator == 0.0, 1e-32, denominator)
            global_diff = np.abs(f1 - f2) < tolerance and np.allclose(gradient, 0, atol=tolerance)
            if global_ratio is np.nan:  # pragma: no cover
                global_ratio = 0
            return np.abs(1.0 - global_ratio) < tolerance or global_diff
        else:
            try:
                names = self.parameter_names_flat()
            except NotImplementedError:
                names = [f"Variable {i}" for i in range(len(x))]
            header = ["Name", "Ratio", "Difference", "Analytical", "Numerical", "dF_ratio"]
            max_names = max([len(names[i]) for i in range(len(names))] + [len(header[0])])
            float_len = 10
            cols = [max_names]
            cols.extend([max(float_len, len(header[i])) for i in range(1, len(header))])
            cols = np.array(cols) + 5
            header_string = ["{h:^{col}}".format(h=header[i], col=cols[i]) for i in range(len(cols))]
            header_string = list(map(lambda s: "|".join(s), [header_string]))
            separator = "-" * len(header_string[0])
            print("\n".join([header_string[0], separator]))

            if target_param is None or target_param is self:
                transformed_index = np.arange(len(x))
            else:
                transformed_index = self._raveled_index_for_transformed(target_param)

            if transformed_index.size == 0:
                print("No free parameters to check")
                return True

            gradient = self._grads(x).copy()
            np.where(gradient == 0, 1e-312, gradient)
            ret = True
            for xind in zip(transformed_index):
                xx = x.copy()
                xx[xind] += step
                f1 = self._objective(xx)
                xx[xind] -= 2.0 * step
                f2 = self._objective(xx)
                if f1 > 1e-15 or f1 < -1e-15 or f2 > 1e-15 or f2 < -1e-15:
                    df_ratio = np.abs((f1 - f2) / min(f1, f2))
                else:  # pragma: no cover
                    df_ratio = 1.0
                df_unstable = df_ratio < df_tolerance
                numerical_gradient = (f1 - f2) / (2.0 * step)
                if np.all(gradient[xind] == 0):  # pragma: no cover
                    ratio = (f1 - f2) == gradient[xind]
                else:
                    ratio = (f1 - f2) / (2.0 * step * gradient[xind])
                difference = np.abs(numerical_gradient - gradient[xind])

                if (np.abs(1.0 - ratio) < tolerance) or np.abs(difference) < tolerance:
                    formatted_name = f"\033[92m {names[xind]} \033[0m"
                    ret &= True
                else:  # pragma: no cover
                    formatted_name = f"\033[91m {names[xind]} \033[0m"
                    ret &= False
                if df_unstable:  # pragma: no cover
                    formatted_name = f"\033[94m {names[xind]} \033[0m"

                r = f"{float(ratio):.6f}"
                d = f"{float(difference):.6f}"
                g = f"{float(gradient[xind]):.6f}"
                ng = f"{float(numerical_gradient):.6f}"
                df = f"{float(df_ratio):.0e}"
                grad_string = "{0:<{c0}}|{1:^{c1}}|{2:^{c2}}|{3:^{c3}}|{4:^{c4}}|{5:^{c5}}".format(
                    formatted_name,
                    r,
                    d,
                    g,
                    ng,
                    df,
                    c0=cols[0] + 9,
                    c1=cols[1],
                    c2=cols[2],
                    c3=cols[3],
                    c4=cols[4],
                    c5=cols[5],
                )
                print(grad_string)

            self.optimizer_array = x
            return ret

    def _repr_html_(self):
        """Representation of the model in html for notebook display."""
        model_details = [
            ["<b>Model</b>", self.name + "<br>"],
            ["<b>Objective</b>", f"{float(self.objective_function())}<br>"],
            ["<b>Number of Parameters</b>", f"{self.size}<br>"],
            ["<b>Number of Optimization Parameters</b>", f"{self._size_transformed()}<br>"],
            ["<b>Updates</b>", f"{self._update_on}<br>"],
        ]
        to_print = (
            [
                """<style type="text/css">
.pd{
    font-family: "Courier New", Courier, monospace !important;
    width: 100%;
    padding: 3px;
}
</style>\n"""
            ]
            + ["<p class=pd>"]
            + [f"{name}: {detail}" for name, detail in model_details]
            + ["</p>"]
        )
        to_print.append(super(Model, self)._repr_html_())
        return "\n".join(to_print)

    def __str__(self, VT100=True):
        model_details = [
            ["Name", self.name],
            ["Objective", f"{float(self.objective_function())}"],
            ["Number of Parameters", f"{self.size}"],
            ["Number of Optimization Parameters", f"{self._size_transformed()}"],
            ["Updates", f"{self._update_on}"],
        ]
        max_len = max(map(len, model_details))
        to_print = (
            [""] + ["{0:{l}} : {1}".format(name, detail, l=max_len) for name, detail in model_details] + ["Parameters:"]
        )
        to_print.append(super(Model, self).__str__(VT100=VT100))
        return "\n".join(to_print)
