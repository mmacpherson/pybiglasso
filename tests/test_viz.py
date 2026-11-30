from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.sparse import csc_array

from pybiglasso import viz


class PlotPath(SimpleNamespace):
    def __len__(self):
        return len(self.lambdas)


@pytest.fixture
def plot_data(monkeypatch):
    seaborn = Mock()
    plot = seaborn.Plot.return_value
    plot.add.return_value = plot
    plot.label.return_value = plot
    plot.layout.return_value = plot
    monkeypatch.setattr(viz, "_so", lambda: seaborn)

    def collect(coef, max_features, feature_names):
        path = PlotPath(
            coef=coef,
            lambdas=10.0 ** -np.arange(coef.shape[1]),
            feature_names=feature_names,
        )
        assert viz.plot_coefficients(path, max_features=max_features) is plot
        return seaborn.Plot.call_args.args[0]

    return collect


@pytest.mark.parametrize(
    ("max_features", "expected_rows"),
    [(None, [0, 1, 2]), (2, [1, 2]), (-1, [1, 2]), (0, []), (10, [1, 2, 0])],
)
def test_plot_coefficients_feature_order(plot_data, max_features, expected_rows):
    coef = csc_array(
        ([0.0, -2.0, 3.0, 4.0, -0.0], ([0, 1, 2, 0, 3], [0, 1, 1, 2, 0])),
        shape=(4, 3),
    )
    names = ("late", "first", "second", "never")
    expected = np.array([[0, 0, 4], [0, -2, 0], [0, 3, 0], [0, 0, 0]])
    data = plot_data(coef, max_features, names)
    np.testing.assert_array_equal(
        data["feature"], np.repeat(names, 3).reshape(4, 3)[expected_rows].ravel()
    )
    np.testing.assert_array_equal(data["coefficient"], expected[expected_rows].ravel())
    np.testing.assert_allclose(
        data["neg_log10_lambda"], np.tile([0, 1, 2], len(expected_rows))
    )


@pytest.mark.parametrize("n_lambdas", [0, 3])
def test_plot_coefficients_empty(plot_data, n_lambdas):
    coef = csc_array((2, n_lambdas))
    data = plot_data(coef, 1, ("one", "two"))
    assert all(values.size == 0 for values in data.values())


def test_plot_coefficients_duplicate_entries_cancel(plot_data):
    coef = csc_array(([1.0, -1.0, 2.0], [0, 0, 1], [0, 3]), shape=(2, 1))
    data = plot_data(coef, 1, ("canceled", "displayed"))
    np.testing.assert_array_equal(data["feature"], ["displayed"])
    np.testing.assert_array_equal(data["coefficient"], [2.0])
    assert coef.nnz == 3


def test_plot_coefficients_densifies_only_selected_rows(plot_data, monkeypatch):
    coef = csc_array(
        ([1.0, 2.0, 3.0], ([500_000, 100_000, 40], [0, 1, 99])),
        shape=(1_000_000, 100),
    )
    original_toarray = csc_array.toarray

    def checked_toarray(self, *args, **kwargs):
        assert self.shape == (1, 100)
        return original_toarray(self, *args, **kwargs)

    monkeypatch.setattr(csc_array, "toarray", checked_toarray)
    data = plot_data(coef, 1, range(coef.shape[0]))
    np.testing.assert_array_equal(data["feature"], np.full(100, 500_000))
    expected = np.zeros(100)
    expected[0] = 1.0
    np.testing.assert_array_equal(data["coefficient"], expected)
