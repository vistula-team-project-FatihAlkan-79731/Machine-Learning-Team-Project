import numpy as np
import pytest

from uarps.models import train as T


def test_focal_gradient_matches_finite_difference():
    obj = T.focal_objective(2.0, 0.25)

    class DS:
        def __init__(self, y):
            self.y = y

        def get_label(self):
            return self.y

        def get_weight(self):
            return None

    y = np.array([0.0, 1.0, 1.0, 0.0])
    z = np.array([-2.0, -0.5, 1.5, 0.3])

    def loss(z):
        p = 1 / (1 + np.exp(-z))
        return np.where(y == 1, -0.25 * (1 - p) ** 2 * np.log(p), -0.75 * p**2 * np.log(1 - p))

    g, h = obj(z, DS(y))
    eps = 1e-5
    num = (loss(z + eps) - loss(z - eps)) / (2 * eps)
    np.testing.assert_allclose(g, num, rtol=1e-4, atol=1e-6)
    assert np.all(h > 0)


def test_standardiser_ignores_nan():
    X = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]])
    s = T.Standardiser().fit(X)
    Z = s.transform(X)
    assert not np.isnan(Z).any()
    assert Z[:, 0].mean() == pytest.approx(0.0, abs=1e-6)


def test_group_of_feature_names():
    assert T.group_of("hist_count_7d") == "hist"
    assert T.group_of("road_road_km_total") == "road"
