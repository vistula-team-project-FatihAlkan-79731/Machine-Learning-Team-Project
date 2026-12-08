import numpy as np
import pandas as pd
import pytest

from uarps.features import build
from uarps.features.history import decayed_intensity
from uarps.features.solar import dark_share, solar_elevation
from uarps.features.traffic_profile import profile_from_hourly

h3 = pytest.importorskip("h3")


def test_past_sum_excludes_current_window():
    n = np.array([[1, 0, 2, 3, 0]], dtype=np.int16)
    np.testing.assert_array_equal(build.past_sum(n, 2)[0], [0, 1, 1, 2, 5])


def test_decayed_matches_reference_implementation():
    rng = np.random.default_rng(0)
    n = rng.poisson(0.2, size=(3, 300)).astype(np.int16)
    out = build.decayed(n, 40)
    kappa = 40 / np.log(2)
    for i in range(3):
        np.testing.assert_allclose(out[i], decayed_intensity(n[i], kappa), rtol=1e-4, atol=1e-5)


def test_same_slot_rate_uses_previous_weeks_only():
    n = np.zeros((1, build.WEEK * 3), dtype=np.int16)
    n[0, 5] = 4  # one event in week 0, slot 5
    r = build.same_slot_rate(n, weeks=2)
    assert r[0, 5] == 0  # not visible in its own window
    assert r[0, 5 + build.WEEK] == pytest.approx(2.0)  # 4 / 2 weeks
    assert r[0, 6 + build.WEEK] == 0


def test_ring_weights_row_normalised():
    c = h3.latlng_to_cell(51.5, -0.12, 8)
    cells = sorted(h3.grid_disk(c, 2))
    w = build.ring_weights(cells, 1)
    sums = np.asarray(w.sum(axis=1)).ravel()
    np.testing.assert_allclose(sums, 1.0, rtol=1e-6)
    assert w[cells.index(c), cells.index(c)] == 0


def test_count_matrix_places_collisions():
    grid = build.make_grid(["a", "b"], 2020, 2020)
    col = pd.DataFrame(
        {
            "cell": ["a", "b", "b", "x"],
            "timestamp": pd.to_datetime(
                ["2020-01-01 01:00", "2020-01-01 05:59", "2020-01-01 05:00", "2020-01-01 05:00"]
            ),
        }
    )
    n = build.count_matrix(col, grid)
    assert n.sum() == 3
    assert n[0, 0] == 1 and n[1, 1] == 2


def test_store_roundtrip(tmp_path):
    grid = build.make_grid(["a", "b", "c"], 2020, 2021)
    n = np.zeros((3, grid.n_windows), dtype=np.int16)
    n[1, 10] = 2
    feats = [
        np.arange(grid.n_windows, dtype=np.float32)[None, :],
        np.array([[1.0], [2.0], [3.0]], dtype=np.float32),
    ]
    build.write_store(tmp_path, grid, [2020, 2021], ["time_idx", "road_x"], iter(feats), n)
    fs = build.FeatureStore(tmp_path)
    row = 10 * 3 + 1  # window 10, cell b (window-major order)
    assert fs.y(2020)[row] == 1 and fs.counts(2020)[row] == 2
    x = fs.rows(2020, np.array([row]))
    assert x[0, 0] == 10 and x[0, 1] == 2.0
    assert fs.n_rows(2021) == 365 * 8 * 3


def test_solar_elevation_noon_and_midnight_london():
    t = pd.DatetimeIndex(["2024-06-21 12:00", "2024-06-21 00:00"])
    e = solar_elevation(t, 51.5, -0.12)
    assert 60 < e[0] < 63  # midsummer noon elevation in London is about 62 degrees
    assert e[1] < -10


def test_dark_share_winter_evening():
    w = pd.date_range("2024-12-21", periods=8, freq="3h")
    d = dark_share(w, 51.5, -0.12)
    assert d[0] == 1.0 and d[4] == 0.0 and d[7] == 1.0


def test_profile_multiplier_averages_to_one_per_day():
    rng = np.random.default_rng(1)
    hourly = rng.random((7, 24))
    hourly /= hourly.sum()
    prof = profile_from_hourly(hourly, 3)
    assert prof.shape == (7, 8)
    assert prof.sum(axis=1).mean() == pytest.approx(1.0)
