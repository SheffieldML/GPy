"""Regression tests for the small bug fixes of 1.16.2."""

import os

import numpy as np
import pytest

import GPy
from GPy.util import datasets, mocap


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_mocap_load_text_data_drops_markers_missing_on_any_axis(tmp_path, axis):
    """A marker with a missing value in X, Y or Z is removed from the data and the connections."""
    data = np.arange(1.0, 28.0).reshape(3, 9)
    data[1, 3 + axis] = -9999.99  # second marker, missing in one frame
    header = [f"{name}_{coord}" for name in ("LHip", "LKnee", "LToe") for coord in "XYZ"]
    lines = ["\t".join(["Frame", "Time", *header, "End"])]
    # parse_text ignores the last column of the file.
    lines += ["\t".join(f"{v:g}" for v in (i, 0.1 * i, *row, 0)) for i, row in enumerate(data)]
    (tmp_path / "walk.txt").write_text("\n".join(lines) + "\n")
    (tmp_path / "connections.txt").write_text("LHip,LKnee\nLHip,LToe\n")

    Y, connect = mocap.load_text_data("walk", str(tmp_path), centre=False)

    np.testing.assert_allclose(Y, data[:, [0, 6, 1, 7, 2, 8]] / 400.0)
    np.testing.assert_array_equal(connect, [[False, True], [True, False]])


def test_drosophila_knirps_builds_x_and_y_on_current_pandas(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    data_set = "drosophila_protein"
    leng = 6
    directory = tmp_path / data_set
    directory.mkdir()
    frame = pd.DataFrame(
        {
            "t": np.arange(leng, dtype=float),
            "x": np.linspace(0, 1, leng),
            "expression1": np.arange(leng, dtype=float) + 10.0,
            "expression2": np.arange(leng, dtype=float) + 20.0,
        }
    )
    frame.to_csv(os.path.join(directory, "becker_et_al.csv"), index=False)
    monkeypatch.setattr(datasets, "data_path", str(tmp_path))
    monkeypatch.setattr(datasets, "data_available", lambda name=None: True)

    result = datasets.drosophila_knirps(data_set)

    X, Y = result["X"], result["Y"]
    assert X.shape == (2 * leng, 3)
    assert Y.shape == (2 * leng, 1)
    np.testing.assert_array_equal(X[:leng, 2], 0)
    np.testing.assert_array_equal(X[leng:, 2], 1)
    np.testing.assert_array_equal(X[:leng, 0], X[leng:, 0])
    np.testing.assert_array_equal(Y[:leng, 0], frame["expression1"].to_numpy())
    np.testing.assert_array_equal(Y[leng:, 0], frame["expression2"].to_numpy())


@pytest.mark.parametrize("sparse", [False, True])
def test_MLP_gradient_after_noise_change(sparse):
    """The kernel gradient follows a change in the noise variance alone."""
    X = np.linspace(0.0, 5.0, 20)[:, None]

    def model(noise):
        kern = GPy.kern.MLP(1)
        if sparse:
            m = GPy.models.SparseGPRegression(X, np.sin(X), kern, Z=X[::5].copy())
        else:
            m = GPy.models.GPRegression(X, np.sin(X), kern)
        m.gradient  # noqa: B018
        m.likelihood.variance = noise
        return m

    m = model(0.2)
    assert m.checkgrad()
    m = model(0.2)
    changed = model(0.2).kern.gradient.copy()
    m.kern.variance = 2.0
    m.kern.variance = 1.0  # evaluates the kernel again
    np.testing.assert_allclose(changed, m.kern.gradient, rtol=1e-6)


@pytest.mark.parametrize("ARD", [False, True])
def test_trunclinear_without_delta(ARD):
    variances = np.array([1.0, 2.0]) if ARD else np.array([1.5])
    X = np.random.default_rng(0).normal(size=(4, 2))
    given = GPy.kern.TruncLinear(2, variances=variances, delta=np.zeros(variances.size), ARD=ARD)
    k = GPy.kern.TruncLinear(2, variances=variances, ARD=ARD)
    assert np.isfinite(k.K(X)).all()
    np.testing.assert_array_equal(k.K(X), given.K(X))


@pytest.mark.parametrize("cross", [False, True])
def test_independent_outputs_gradients_if_an_index_is_absent(cross):
    k = GPy.kern.IndependentOutputs([GPy.kern.RBF(1), GPy.kern.RBF(1, variance=5.0, lengthscale=0.3, name="b")])
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(0, 1, 4), np.ones(4)])
    X2 = np.column_stack([rng.uniform(0, 1, 5), np.arange(5) % 2]) if cross else None
    dL_dK = rng.normal(size=(4, 5 if cross else 4))
    numerical = np.zeros(X.shape)
    for i in range(4):
        step = np.zeros(X.shape)
        step[i, 0] = 1e-6
        numerical[i, 0] = np.sum(dL_dK * (k.K(X + step, X2) - k.K(X - step, X2))) / 2e-6
    np.testing.assert_allclose(k.gradients_X(dL_dK, X, X2), numerical, rtol=1e-5, atol=1e-7)
