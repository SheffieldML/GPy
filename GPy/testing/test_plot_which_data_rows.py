"""which_data_rows / which_data_ycols must accept ndarray selectors."""

import numpy as np

from GPy.plotting.gpy_plot.plot_util import get_which_data_rows, get_which_data_ycols


class _Dummy:
    output_dim = 3


def test_which_data_rows_all_and_none():
    assert get_which_data_rows(_Dummy(), "all") == slice(None)
    assert get_which_data_rows(_Dummy(), None) == slice(None)


def test_which_data_rows_accepts_ndarray():
    rows = np.array([0, 2, 4])
    assert np.array_equal(get_which_data_rows(_Dummy(), rows), rows)
    mask = np.array([True, False, True])
    assert np.array_equal(get_which_data_rows(_Dummy(), mask), mask)


def test_which_data_ycols_accepts_ndarray():
    cols = np.array([0, 1])
    assert np.array_equal(get_which_data_ycols(_Dummy(), cols), cols)
    assert np.array_equal(get_which_data_ycols(_Dummy(), "all"), np.arange(3))
