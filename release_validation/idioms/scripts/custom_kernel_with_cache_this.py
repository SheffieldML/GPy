# ruff: noqa: TID251
"""Idiom `custom_kernel_with_cache_this` — CIP-001D usage pattern.

Tolerance tier: fitted.
"""

from __future__ import annotations

import numpy as np

import GPy

from release_validation.idioms.scripts._helpers import data, r, main

FITTED = True


def run():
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


if __name__ == "__main__":
    main(run)
