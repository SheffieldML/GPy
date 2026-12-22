# Writing Forward-Compatible Custom Kernels

In GPy 1, custom kernels subclass `GPy.kern.Kern` and implement both forward
evaluation (`K`, `Kdiag`) and hand-coded gradients (`update_gradients_full`,
`update_gradients_diag`, `gradients_X`). In a functional successor, gradients
can be obtained from pure forward functions.

To keep custom kernels easy to port, separate your **pure numerical forward
kernel** from the GPy 1 wrapper class — the same pattern used across GPy 1.20
under [CIP-0016](../../cip/cip0016.md).

## Pattern: pure ops function + thin GPy 1 `Kern` wrapper

1. **Write pure `K` and `Kdiag` functions** that take plain arrays and explicit
   hyperparameters, with no `Param` objects, no in-place array mutation, and no
   hidden global state:

```python
import numpy as np


def my_kernel_K(X, X2, variance, lengthscale, xp=np):
    """Pure covariance matrix evaluation (N x Q, M x Q -> N x M)."""
    X2 = X if X2 is None else X2
    diff = (X[:, None, :] - X2[None, :, :]) / lengthscale
    sq_dist = xp.sum(diff ** 2, axis=-1)
    return variance * xp.exp(-0.5 * sq_dist)


def my_kernel_Kdiag(X, variance, xp=np):
    """Pure diagonal covariance evaluation (N x Q -> N,)."""
    return xp.full((X.shape[0],), variance, dtype=X.dtype)
```

2. **Keep the GPy 1 `Kern` class as a thin wrapper** that delegates `K` and
   `Kdiag` to those pure functions, and stores GPy 1's analytical gradient
   methods alongside them:

```python
import numpy as np
import GPy


class MyKernel(GPy.kern.Kern):
    def __init__(self, input_dim, variance=1.0, lengthscale=1.0, active_dims=None):
        super().__init__(input_dim, active_dims, "my_kernel")
        self.variance = GPy.core.Param("variance", variance)
        self.lengthscale = GPy.core.Param("lengthscale", lengthscale)
        self.variance.constrain_positive()
        self.lengthscale.constrain_positive()
        self.link_parameters(self.variance, self.lengthscale)

    def K(self, X, X2=None):
        return my_kernel_K(X, X2, float(self.variance), float(self.lengthscale))

    def Kdiag(self, X):
        return my_kernel_Kdiag(X, float(self.variance))

    # Implement update_gradients_full / update_gradients_diag / gradients_X
    # for GPy 1 optimisation, and verify them with model.checkgrad().
```

## What your 1.16 custom kernel sees in 1.20

- **`FutureWarning` on `Param`.** `GPy.core.Param` (also `GPy.Param`, `GPy.Parameterized`
  and `GPy.ObsAr`) warns on construction in 1.20, so the wrapper above warns once per
  parameter. There is no replacement inside GPy 1: GPy 2 holds parameters as plain
  arrays in a functional tree, which is why the numerical code belongs in the pure
  functions and only the wrapper needs rewriting. The class keeps working in 1.20.
- **No `paramz` imports.** `import paramz` and `paramz.*` paths also warn. Import the
  names you need from `GPy` instead.
- **No Cython.** A kernel that imported GPy's compiled helpers (`stationary_cython`,
  `linalg_cython`, `choleskies_cython`) must use the NumPy equivalents. Those modules
  were internal and are gone.
- **Gradients.** Hand-written gradient methods work as before. Check them with
  `model.checkgrad()`; `unconstrain*` now refreshes the optimiser vector, which only
  changes behaviour if you call it between optimisations.

## Rules for pure ops functions (CIP-0016)

For reference implementations in GPy 1.20, see
`GPy/kern/src/stationary_ops.py` and `GPy/util/backend.py`. Following these
rules ensures your forward functions compose cleanly under both NumPy and
array-transformation backends (such as JAX):

- **No in-place mutation** (`out[...] = ...`, `+=`, `*=`); return new arrays.
- **No `Param` / `ObsAr` / caching decorators** inside the ops function.
- **Avoid zero-distance square-root NaNs**: guard `sqrt(r2)` on the diagonal
  so reverse-mode autodiff stays finite at `X == X2` (see `_safe_sqrt` in
  `GPy/kern/src/stationary_ops.py`).
- **Explicit randomness**: if your custom code draws random numbers, accept an
  optional `rng=None` parameter and normalise via `GPy.util.rng.as_rng(rng)`.
- **Explicit shapes**: follow GPy's conventions (`X`: `(N, Q)`, `Y`: `(N, D)`,
  `K(X, X2)`: `(N, M)`, `Kdiag(X)`: `(N,)`).
