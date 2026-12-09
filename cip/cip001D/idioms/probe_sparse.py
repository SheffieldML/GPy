"""CIP-001D probe: is a post-optimisation difference in the objective, or only in the optimiser path?

Prints log-likelihood, last three gradients and a prediction at fixed parameters, then after
optimising from the same start. Run under two GPy versions and compare the output.
"""

import json

import numpy as np

import GPy

rng = np.random.RandomState(1)
X = rng.uniform(-3, 3, (200, 1))
Y = np.sin(X) + 0.1 * rng.randn(200, 1)

out = {}
cases = [
    ("SparseGPRegression", GPy.models.SparseGPRegression, {"num_inducing": 10}),
    ("GPRegression", GPy.models.GPRegression, {}),
]
for name, model_class, kwargs in cases:
    np.random.seed(0)
    m = model_class(X, Y, **kwargs)
    z = []
    if hasattr(m, "Z"):
        m.Z[:] = np.linspace(-3, 3, 10)[:, None]
        z = m.Z.values.ravel()
    m[:] = np.r_[z, [1.3, 0.8, 0.02]]
    out[name] = {
        "ll": float(np.squeeze(m.log_likelihood())),
        "grad": m.gradient[-3:].tolist(),
        "mu": m.predict(np.array([[0.3]]))[0].item(),
    }
    np.random.seed(0)
    m.optimize()
    out[name]["ll_opt"] = float(np.squeeze(m.log_likelihood()))
    out[name]["f_evals"] = m.optimization_runs[-1].funct_eval

print(json.dumps(out))
