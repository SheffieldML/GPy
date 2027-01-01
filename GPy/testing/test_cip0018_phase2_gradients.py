"""CIP-0018 Phase 2: input and diagonal gradients of the multi-output, derivative and differential equation kernels."""

import numpy as np
import pytest

import GPy

W = np.array([[1.0, 0.5], [-0.7, 1.2]])
ODE = {
    "EQ_ODE1": lambda: GPy.kern.EQ_ODE1(2, output_dim=2, rank=2, W=W, lengthscale=[0.8, 1.5], decay=[0.6, 1.4]),
    # One output oscillates and the other is overdamped.
    "EQ_ODE2": lambda: GPy.kern.EQ_ODE2(
        2, output_dim=2, rank=2, W=W, lengthscale=[0.8, 1.5], C=[0.6, 3.0], B=[1.0, 1.2]
    ),
    "EQ_ODE2-critical": lambda: GPy.kern.EQ_ODE2(
        2, output_dim=2, rank=2, W=W, lengthscale=[0.8, 1.5], C=[2.0, 3.0], B=[1.0, 1.2]
    ),
}


def _numerical(f, x, h=1e-5):
    grad = np.zeros(x.shape)
    for i in np.ndindex(*x.shape):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        grad[i] = (f(up) - f(down)) / (2 * h)
    return grad


def _check(k, X, X2, rng, rtol=1e-4, atol=1e-5):
    """Input and parameter gradients for the full, cross and diagonal covariance. The last dimension is an index."""
    np.testing.assert_allclose(k.Kdiag(X), np.diag(k.K(X)), atol=1e-7)
    theta = np.array(k.param_array).copy()
    n = X.shape[0]
    # ``dL`` is not symmetric when X2 is None, so that both inputs must contribute.
    for part, shape in (("full", (n, n)), ("cross", (n, X2.shape[0])), ("diag", n)):
        dL = rng.normal(size=shape)
        other = X2 if part == "cross" else None

        def value(X, part=part, dL=dL, other=other):
            return np.sum(dL * (k.Kdiag(X) if part == "diag" else k.K(X, other)))

        def value_at(theta, value=value):
            k[:] = theta
            return value(X)

        if part == "diag":
            k.update_gradients_diag(dL, X)
            dX = k.gradients_X_diag(dL, X)
        else:
            k.update_gradients_full(dL, X, other)
            dX = k.gradients_X(dL, X, other)
        gradient = k.gradient.copy()
        expected = _numerical(value, X)
        np.testing.assert_allclose(dX[:, :-1], expected[:, :-1], rtol=rtol, atol=atol, err_msg=part)
        np.testing.assert_array_equal(dX[:, -1], 0.0)
        np.testing.assert_allclose(gradient, _numerical(value_at, theta), rtol=rtol, atol=atol, err_msg=part)
        k[:] = theta


# Outputs have an index below 2, and latent forces one from 2.
@pytest.mark.parametrize(
    "index,index2",
    [
        ([0, 0, 1, 1, 0], [0, 1, 1]),
        ([2, 3, 2, 3], [2, 3, 3]),
        ([0, 1, 0], [2, 3]),
        ([2, 3, 3], [0, 1]),
        ([0, 2, 1, 3, 0, 2], [3, 0, 1, 2]),
    ],
    ids=["outputs", "forces", "outputs-forces", "forces-outputs", "mixed"],
)
@pytest.mark.parametrize("name", ODE)
def test_ode_gradients(name, index, index2):
    rng = np.random.default_rng(0)
    X, X2 = (np.column_stack([rng.uniform(0.2, 4.0, len(i)), i]).astype(float) for i in (index, index2))
    _check(ODE[name](), X, X2, rng)


@pytest.mark.parametrize("name", ODE)
def test_ode_input_gradients_at_time_zero_are_finite(name):
    X = np.array([[0.0, 0], [0.0, 1], [1.0, 0], [0.0, 2], [1.0, 3]])
    k = ODE[name]()
    assert np.all(np.isfinite(k.gradients_X(np.ones((5, 5)), X)))
    # The outputs start at rest, so their variance is flat at zero.
    np.testing.assert_allclose(k.gradients_X_diag(np.ones(5), X)[[0, 1, 3, 4]], 0.0, atol=1e-12)


@pytest.mark.parametrize("inference", ["VarDTC", "FITC"])
@pytest.mark.parametrize("name", ["EQ_ODE1", "EQ_ODE2"])
def test_ode_sparse_model_with_forces_as_inducing_points(name, inference):
    rng = np.random.default_rng(1)
    index = np.repeat([0, 1], 6)
    X = np.column_stack([np.tile(np.linspace(0.3, 4.0, 6), 2), index])
    # One inducing point is for an output, and the others are for the latent forces.
    Z = np.array([[0.5, 2.0], [2.0, 2.0], [3.5, 2.0], [1.0, 3.0], [3.0, 3.0], [2.5, 0.0]])
    method = getattr(GPy.inference.latent_function_inference, inference)()
    m = GPy.core.SparseGP(
        X, rng.normal(size=(12, 1)), Z, ODE[name](), GPy.likelihoods.Gaussian(variance=0.2), inference_method=method
    )
    m.Z[:, 1].fix()
    assert m.checkgrad(step=1e-5, tolerance=1e-2)


def _outputs(rng, n_outputs, D):
    return GPy.util.multioutput.build_XY([rng.normal(size=(4 + i % 2, D)) for i in range(n_outputs)])[0]


def _shared():
    k = GPy.kern.RBF(2, lengthscale=0.9)
    return [k, k, GPy.kern.Matern52(2)]


@pytest.mark.parametrize(
    "make_kernels",
    [
        lambda: [GPy.kern.RBF(2, lengthscale=0.9), GPy.kern.Matern32(2)],
        _shared,
        lambda: [GPy.kern.RBF(2), GPy.kern.White(2)],
        lambda: [GPy.kern.RBF(2) + GPy.kern.White(2), GPy.kern.Linear(2)],
        lambda: GPy.kern.RBF(2),
    ],
    ids=["two kernels", "shared", "white", "sum", "not a list"],
)
def test_multioutput_gradients(make_kernels):
    rng = np.random.default_rng(2)
    kernels = make_kernels()
    n_outputs = len(kernels) if isinstance(kernels, list) else 1
    _check(GPy.kern.MultioutputKern(kernels), _outputs(rng, n_outputs, 2), _outputs(rng, n_outputs, 2), rng)


def test_multioutput_gradients_with_inputs_not_in_order():
    """The rows of an output need not be together."""
    rng = np.random.default_rng(3)
    k = GPy.kern.MultioutputKern([GPy.kern.RBF(2) + GPy.kern.White(2), GPy.kern.Linear(2)])
    X = np.column_stack([rng.normal(size=(6, 2)), [0, 1, 1, 0, 0, 1]])
    X2 = np.column_stack([rng.normal(size=(4, 2)), [1, 0, 1, 1]])
    _check(k, X, X2, rng)


@pytest.mark.parametrize("D", [1, 2, 3])
@pytest.mark.parametrize(
    "make_base",
    [
        lambda D: GPy.kern.RBF(D, variance=1.3, ARD=True, lengthscale=0.7 * np.arange(1, D + 1)),
        lambda D: GPy.kern.StdPeriodic(D, period=2.7),
        lambda D: GPy.kern.RBF(D) * GPy.kern.StdPeriodic(D, period=2.7),
    ],
    ids=["RBF", "StdPeriodic", "product"],
)
def test_derivative_kernel_gradients(make_base, D):
    rng = np.random.default_rng(4)
    base = make_base(D)
    k = GPy.kern.MultioutputDerivativeKern([base] + [GPy.kern.DiffKern(base, d) for d in range(D)])
    _check(k, _outputs(rng, D + 1, D), _outputs(rng, D + 1, D), rng)


def test_derivative_kernel_with_an_unrelated_output():
    rng = np.random.default_rng(5)
    base = GPy.kern.RBF(2)
    k = GPy.kern.MultioutputDerivativeKern([base, GPy.kern.DiffKern(base, 1), GPy.kern.Matern32(2)])
    _check(k, _outputs(rng, 3, 2), _outputs(rng, 3, 2), rng)


def test_derivative_kernel_with_active_dims():
    """``dimension`` counts the dimensions of ``X``, not those of the base kernel."""
    rng = np.random.default_rng(6)
    base = GPy.kern.RBF(1, lengthscale=0.9, active_dims=[1])
    k = GPy.kern.MultioutputDerivativeKern([base, GPy.kern.DiffKern(base, 1)])
    X, X2 = _outputs(rng, 2, 2), _outputs(rng, 2, 2)
    _check(k, X, X2, rng)

    same = GPy.kern.RBF(1, lengthscale=0.9)
    reference = GPy.kern.MultioutputDerivativeKern([same, GPy.kern.DiffKern(same, 0)])
    np.testing.assert_allclose(k.K(X, X2), reference.K(X[:, 1:], X2[:, 1:]), rtol=1e-12)


def test_diffkern_gradients_are_those_of_its_own_covariance():
    rng = np.random.default_rng(7)
    k = GPy.kern.DiffKern(GPy.kern.RBF(2, lengthscale=0.9), 1)
    X, X2 = rng.normal(size=(5, 2)), rng.normal(size=(4, 2))
    for dL, other in ((rng.normal(size=(5, 5)), None), (rng.normal(size=(5, 4)), X2)):
        expected = _numerical(lambda X, dL=dL, other=other: np.sum(dL * k.K(X, other)), X)
        np.testing.assert_allclose(k.gradients_X(dL, X, other), expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("inference", ["VarDTC", "FITC"])
def test_sparse_model_with_derivative_observations(inference):
    rng = np.random.default_rng(8)
    x = np.linspace(-2.0, 2.0, 7)[:, None]
    base = GPy.kern.RBF(1)
    k = GPy.kern.MultioutputDerivativeKern([base, GPy.kern.DiffKern(base, 0)])
    X, Y, _ = GPy.util.multioutput.build_XY([x, x], [np.sin(x), np.cos(x)])
    Z = GPy.util.multioutput.build_XY([rng.uniform(-2, 2, (3, 1)), rng.uniform(-2, 2, (3, 1))])[0]
    method = getattr(GPy.inference.latent_function_inference, inference)()
    m = GPy.core.SparseGP(X, Y, Z, k, GPy.likelihoods.Gaussian(variance=0.1), inference_method=method)
    m.Z[:, 1].fix()
    assert m.checkgrad(step=1e-5, tolerance=1e-2)
