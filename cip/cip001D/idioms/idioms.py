# ruff: noqa: TID251
# These idioms import paramz directly on purpose: that is what user code does.
"""Prototype for CIP-001D. Common GPy usage idioms harvested from public code, run under two GPy versions and diffed.

Each idiom returns a dict of numbers (or raises). Prints one JSON line per idiom.
"""

import json
import pickle
import traceback
import warnings

import numpy as np

import GPy

OUT = {}


def idiom(fn):
    name = fn.__name__
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            np.random.seed(0)
            res = fn()
            OUT[name] = {"ok": True, "res": res}
        except Exception as e:
            OUT[name] = {"ok": False, "err": f"{type(e).__name__}: {e}"[:300], "tb": traceback.format_exc()[-600:]}
        cats = sorted(
            {f"{x.category.__name__}: {str(x.message)[:120]}" for x in w if not issubclass(x.category, ImportWarning)}
        )
        OUT[name]["warnings"] = cats
    return fn


def data(n=30, d=1):
    rng = np.random.RandomState(1)
    X = rng.uniform(-3, 3, (n, d))
    Y = np.sin(X).sum(1, keepdims=True) + 0.1 * rng.randn(n, 1)
    return X, Y


def r(x):
    return np.round(np.asarray(x, dtype=float).ravel()[:6], 6).tolist()


@idiom
def basic_regression():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))
    m.optimize()
    mu, var = m.predict(np.array([[0.5], [1.0]]))
    return {"ll": float(m.log_likelihood()), "mu": r(mu), "var": r(var), "params": r(m.param_array)}


@idiom
def inplace_X_mutation_cache():
    # Pattern from BO loops: mutate model.X in place, or set_XY, then predict. Stale caches would show here.
    X, Y = data()
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))
    ll0 = float(m.log_likelihood())
    m.set_XY(X[:20], Y[:20])
    ll1 = float(m.log_likelihood())
    m.set_XY(X, Y)
    ll2 = float(m.log_likelihood())
    return {"ll0": ll0, "ll_sub": ll1, "ll_back": ll2}


@idiom
def param_assignment_then_predict():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))
    m.kern.lengthscale = 0.3
    a = m.predict(np.array([[0.2]]))[0]
    m.kern.lengthscale[:] = 2.0
    b = m.predict(np.array([[0.2]]))[0]
    m.Gaussian_noise.variance = 0.5
    c = m.predict(np.array([[0.2]]))[1]
    return {"a": r(a), "b": r(b), "c": r(c)}


@idiom
def param_array_bulk_write_and_update():
    # README pattern: m[:] = saved ; also people write m.param_array[:] then m.update_model(True)/parameters_changed()
    X, Y = data()
    m = GPy.models.GPRegression(X, Y, GPy.kern.RBF(1))
    m[:] = np.array([2.0, 0.7, 0.05])
    ll_a = float(m.log_likelihood())
    m.param_array[:] = np.array([1.0, 1.0, 1.0])
    m.parameters_changed()
    ll_b = float(m.log_likelihood())
    m.optimizer_array = np.log(np.array([2.0, 0.7, 0.05]))
    ll_c = float(m.log_likelihood())
    return {"ll_a": ll_a, "ll_b": ll_b, "ll_c": ll_c}


@idiom
def custom_kernel_with_cache_this():
    # Users subclass Kern and decorate with Cache_this from paramz or GPy.util.caching
    from paramz.caching import Cache_this

    class MyRBF(GPy.kern.Kern):
        def __init__(self, input_dim, variance=1.0, ls=1.0, active_dims=None):
            super().__init__(input_dim, active_dims, "myrbf")
            self.variance = GPy.core.Param("variance", variance, GPy.core.parameterization.transformations.Logexp())
            self.ls = GPy.core.Param("ls", ls, GPy.core.parameterization.transformations.Logexp())
            self.link_parameters(self.variance, self.ls)

        @Cache_this(limit=3)
        def K(self, X, X2=None):
            X2 = X if X2 is None else X2
            d = ((X[:, None, :] - X2[None, :, :]) ** 2).sum(-1)
            return self.variance * np.exp(-0.5 * d / self.ls**2)

        def Kdiag(self, X):
            return np.full(X.shape[0], float(self.variance))

        def update_gradients_full(self, dL_dK, X, X2=None):
            X2 = X if X2 is None else X2
            d = ((X[:, None, :] - X2[None, :, :]) ** 2).sum(-1)
            E = np.exp(-0.5 * d / self.ls**2)
            self.variance.gradient = np.sum(dL_dK * E)
            self.ls.gradient = np.sum(dL_dK * self.variance * E * d / self.ls**3)

        def update_gradients_diag(self, dL_dKdiag, X):
            self.variance.gradient = np.sum(dL_dKdiag)
            self.ls.gradient = 0.0

    X, Y = data()
    k = MyRBF(1)
    m = GPy.models.GPRegression(X, Y, k)
    ok = bool(m.checkgrad())
    ll0 = float(m.log_likelihood())
    k.ls = 0.4  # must invalidate the cached K
    ll1 = float(m.log_likelihood())
    m.optimize()
    return {"checkgrad": ok, "ll0": ll0, "ll_after_ls_change": ll1, "ll_opt": float(m.log_likelihood())}


@idiom
def gpy_util_caching_import():
    from GPy.util.caching import Cache_this  # noqa: F401

    return {"ok": True}


@idiom
def paramz_direct_imports():
    import paramz
    from paramz import Param, Parameterized  # noqa: F401
    from paramz.transformations import Logexp  # noqa: F401

    p = GPy.core.Param("a", 1.0)
    return {"same_param_class": isinstance(p, paramz.Param)}


@idiom
def custom_parameterized_model():
    class Toy(GPy.core.Model):
        def __init__(self):
            super().__init__("toy")
            self.a = GPy.core.Param("a", 2.0)
            self.link_parameter(self.a)

        def log_likelihood(self):
            return -float(((self.a - 3.0) ** 2).item())

        def parameters_changed(self):
            self.a.gradient = -2 * (self.a - 3.0)

    t = Toy()
    t.optimize()
    return {"a": r(t.a)}


@idiom
def sparse_regression():
    X, Y = data(200)
    m = GPy.models.SparseGPRegression(X, Y, num_inducing=10)
    m.optimize()
    return {"ll": float(np.squeeze(m.log_likelihood())), "mu": r(m.predict(np.array([[0.3]]))[0])}


@idiom
def classification_ep():
    X, _ = data(60)
    Y = (X > 0).astype(float)
    m = GPy.models.GPClassification(X, Y)
    m.optimize()
    return {"ll": float(m.log_likelihood()), "p": r(m.predict(np.array([[0.5], [-0.5]]))[0])}


@idiom
def coregionalized():
    X1, Y1 = data(20)
    X2, Y2 = data(15)
    k = GPy.util.multioutput.ICM(input_dim=1, num_outputs=2, kernel=GPy.kern.RBF(1))
    m = GPy.models.GPCoregionalizedRegression([X1, X2], [Y1, Y2 + 1], kernel=k)
    m.optimize()
    Xn = np.array([[0.3, 1.0]])
    mu, var = m.predict(Xn, Y_metadata={"output_index": np.array([[1]])})
    return {"ll": float(m.log_likelihood()), "mu": r(mu)}


@idiom
def bayesian_gplvm():
    rng = np.random.RandomState(0)
    Y = rng.randn(40, 5)
    m = GPy.models.BayesianGPLVM(Y, 2, num_inducing=8)
    m.optimize(max_iters=50)
    return {"ll": round(float(np.squeeze(m.log_likelihood())), 4)}


@idiom
def float_of_sparse_log_likelihood():
    # Very common idiom: float(m.log_likelihood()). Sparse models return a (1, 1) array,
    # which NumPy >= 2.5 refuses to convert. Records a pre-existing papercut, not a 1.16 regression.
    X, Y = data(50)
    m = GPy.models.SparseGPRegression(X, Y, num_inducing=5)
    return {"ll": float(m.log_likelihood())}


@idiom
def hmc_full_priors():
    # Correct usage: prior on every unfixed parameter (kernel + noise).
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    prior = GPy.priors.Gamma.from_EV(1.0, 10.0)
    m.kern.set_prior(prior)
    m.Gaussian_noise.variance.set_prior(prior)
    hmc = GPy.inference.mcmc.HMC(m, stepsize=0.05)
    s = hmc.sample(num_samples=20)
    return {"shape": list(s.shape)}


@idiom
def hmc_mixed_priors():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m.kern.variance.set_prior(GPy.priors.LogGaussian(0.0, 1.0))
    m.kern.lengthscale.set_prior(GPy.priors.Gamma.from_EV(1.0, 10.0))
    m.Gaussian_noise.variance.set_prior(GPy.priors.Gamma.from_EV(0.1, 1.0))
    hmc = GPy.inference.mcmc.HMC(m, stepsize=0.05)
    s = hmc.sample(num_samples=20)
    return {"shape": list(s.shape)}


@idiom
def priors_and_constraints():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m.kern.lengthscale.constrain_bounded(0.1, 5.0)
    m.kern.variance.set_prior(GPy.priors.LogGaussian(0, 1))
    m.Gaussian_noise.variance.fix(0.01)
    m.optimize()
    return {"params": r(m.param_array), "lp": float(m.log_prior())}


@idiom
def optimize_restarts():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m.optimize_restarts(num_restarts=3, verbose=False)
    return {"ll": round(float(m.log_likelihood()), 5)}


@idiom
def pickle_roundtrip():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m.optimize()
    m2 = pickle.loads(pickle.dumps(m))
    return {"ll": float(m2.log_likelihood()), "mu": r(m2.predict(np.array([[0.1]]))[0])}


@idiom
def to_dict_roundtrip():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m.optimize()
    d = m.to_dict()
    m2 = GPy.models.GPRegression.from_dict(d)
    return {"ll": float(m2.log_likelihood()), "keys": sorted(d.keys())}


@idiom
def predictive_gradients_and_samples():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m.optimize()
    dmu, dv = m.predictive_gradients(np.array([[0.3], [1.2]]))
    s = m.posterior_samples_f(np.array([[0.3], [1.2]]), size=3)
    q = m.predict_quantiles(np.array([[0.3]]))
    return {"dmu": r(dmu), "dv": r(dv), "s_shape": list(s.shape), "q": r(np.hstack(q))}


@idiom
def normalizer_and_mean_function():
    X, Y = data()
    mf = GPy.mappings.Linear(1, 1)
    m = GPy.models.GPRegression(X, Y + 5, normalizer=True, mean_function=mf)
    m.optimize()
    return {"mu": r(m.predict(np.array([[0.3]]))[0])}


@idiom
def kernel_algebra_and_active_dims():
    X, Y = data(30, 3)
    k = (
        GPy.kern.RBF(2, active_dims=[0, 1], ARD=True) * GPy.kern.Linear(1, active_dims=[2])
        + GPy.kern.Bias(3)
        + GPy.kern.White(3)
    )
    m = GPy.models.GPRegression(X, Y, k)
    m.optimize()
    return {"ll": float(m.log_likelihood()), "n": int(m.size)}


@idiom
def heteroscedastic():
    X, Y = data()
    m = GPy.models.GPHeteroscedasticRegression(X, Y, GPy.kern.RBF(1))
    m[".*het_Gauss.variance"] = 0.05
    m.het_Gauss.variance.fix()
    m.optimize()
    return {"ll": float(m.log_likelihood())}


@idiom
def warped_gp():
    X, Y = data()
    m = GPy.models.WarpedGP(X, np.exp(Y))
    m.optimize(max_iters=50)
    return {"ll": round(float(m.log_likelihood()), 4)}


@idiom
def regex_param_access_and_print():
    X, Y = data()
    m = GPy.models.GPRegression(X, Y)
    m[".*lengthscale"] = 0.5
    m[".*variance"].constrain_positive()
    s = str(m)
    return {"len_str": len(s) > 0, "names": m.parameter_names()}


if __name__ == "__main__":
    print(json.dumps({"version": GPy.__version__, "results": OUT}, default=str))
