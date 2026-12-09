"""Build the cell x window feature store from the prepared data in ``data/interim``.

Usage: ``python scripts/build_features.py [--interim data/interim] [--out data/processed]``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uarps.config import load_config  # noqa: E402
from uarps.features import build  # noqa: E402
from uarps.features.traffic_profile import load_profile  # noqa: E402

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def bank_holidays(years: list[int]) -> set[pd.Timestamp]:
    import holidays

    hol = holidays.UnitedKingdom(subdiv="ENG", years=years)
    return {pd.Timestamp(d) for d in hol}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", default=str(ROOT / "data" / "interim"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--first-year", type=int, default=2017)
    ap.add_argument("--last-year", type=int, default=2025)
    ap.add_argument("--store-from", type=int, default=2018, help="first year written to disk")
    args = ap.parse_args()
    cfg = load_config()
    interim = Path(args.interim)

    cells_df = pd.read_parquet(interim / "cells.parquet")
    cells = cells_df["cell"].tolist()
    grid = build.make_grid(cells, args.first_year, args.last_year)
    years_all = list(range(args.first_year, args.last_year + 1))
    years_store = list(range(args.store_from, args.last_year + 1))
    log(f"{grid.n_cells} cells x {grid.n_windows} windows")

    col = pd.read_parquet(interim / "collisions.parquet")
    col = col[col["in_study_area"]]
    n = build.count_matrix(col, grid)
    log(f"collisions placed: {int(n.sum())} of {len(col)}")

    year_of_window = (grid.windows.year.to_numpy() - args.first_year).astype(int)

    # ---- static road features --------------------------------------------------
    road = pd.read_parquet(interim / "road_features.parquet").set_index("cell").reindex(cells)
    road = road.fillna(0.0)

    # ---- traffic ---------------------------------------------------------------
    aadf = pd.read_parquet(interim / "aadf.parquet")
    tr = build.aadf_cell_year(aadf, cells, years_all)
    profiles = load_profile(interim)  # {year: (7, 8)}, rows = Monday..Sunday
    dow = grid.windows.dayofweek.to_numpy()
    wod = (grid.windows.hour // build.WINDOW_HOURS).to_numpy()
    yrs = grid.windows.year.to_numpy()
    share = np.empty(grid.n_windows, dtype=np.float32)
    prof_years = sorted(profiles)
    for y in np.unique(yrs):
        src = max([p for p in prof_years if p <= y - 1], default=prof_years[0])  # previous year
        m = yrs == y
        share[m] = profiles[src][dow[m], wod[m]]
    share = share[None, :]
    ring1 = build.ring_weights(cells, 1)
    ring2 = build.ring_weights(cells, 2)

    # ---- weather -----------------------------------------------------------------
    hourly = pd.read_parquet(interim / "weather_hourly.parquet")
    wp = build.weather_point_features(hourly, grid)
    cell_point = (
        pd.read_parquet(interim / "weather_cell_point.parquet").set_index("cell").reindex(cells)
    )
    points = sorted(hourly["point_id"].unique())
    p_index = cell_point["point_id"].map({p: i for i, p in enumerate(points)}).to_numpy()

    # ---- time ----------------------------------------------------------------------
    covid = [tuple(p) for p in cfg["time"]["covid_periods"]]
    tf = build.time_features(grid.windows, bank_holidays(years_all), covid)

    names: list[str] = []
    producers = []

    def add(name, fn):
        names.append(name)
        producers.append(fn)

    # history
    add("hist_count_7d", lambda: build.past_sum(n, 7 * build.DAY))
    add("hist_count_30d", lambda: build.past_sum(n, 30 * build.DAY))
    add("hist_count_365d", lambda: build.past_sum(n, build.YEAR))
    add("hist_decay_30d", lambda: build.decayed(n, 30 * build.DAY))
    add("hist_decay_365d", lambda: build.decayed(n, 365 * build.DAY))
    add("hist_same_slot_52w", lambda: build.same_slot_rate(n, 52))
    add("hist_lag1_count_30d", lambda: ring1 @ build.past_sum(n, 30 * build.DAY))
    add("hist_lag2_count_365d", lambda: ring2 @ build.past_sum(n, build.YEAR))
    add("hist_lag1_decay_365d", lambda: ring1 @ build.decayed(n, 365 * build.DAY))
    # traffic
    add("traffic_exposure_vkm", lambda: tr["vkm"][:, year_of_window] * share)
    add("traffic_daily_vkm", lambda: tr["vkm"][:, year_of_window])
    add("traffic_lag1_daily_vkm", lambda: (ring1 @ tr["vkm"])[:, year_of_window])
    add("traffic_hgv_share", lambda: tr["hgv_share"][:, year_of_window])
    add("traffic_motorcycle_share", lambda: tr["mc_share"][:, year_of_window])
    add("traffic_cycles", lambda: tr["cycles"][:, year_of_window])
    add("traffic_count_points", lambda: tr["points"][:, year_of_window])
    add("traffic_estimated_share", lambda: tr["est"][:, year_of_window])
    add("traffic_profile_share", lambda: share)
    # weather
    for key, name in [
        ("precipitation", "weather_precipitation"),
        ("snowfall", "weather_snowfall"),
        ("temperature_2m", "weather_temperature"),
        ("wind_speed_10m", "weather_wind_max"),
        ("cloud_cover", "weather_cloud_cover"),
        ("precip_prev_window", "weather_precip_prev_window"),
        ("precip_prev_24h", "weather_precip_prev_24h"),
    ]:
        add(name, lambda key=key: wp[key][p_index])
    # time
    for key, arr in tf.items():
        add(key, lambda arr=arr: arr[None, :])
    # road
    for c in road.columns:
        add(f"road_{c}", lambda c=c: road[c].to_numpy(dtype=np.float32)[:, None])

    def gen():
        for name, fn in zip(names, producers, strict=True):
            t = time.time()
            arr = fn()
            log(f"feature {name} ({time.time() - t:.1f}s)")
            yield arr

    build.write_store(args.out, grid, years_store, names, gen(), n)
    summary = {
        "n_cells": grid.n_cells,
        "n_features": len(names),
        "positives_per_year": {
            str(y): int((n[:, grid.year_slice(y)] > 0).sum()) for y in years_all
        },
        "collisions_per_year": {str(y): int(n[:, grid.year_slice(y)].sum()) for y in years_all},
        "rows_per_year": {
            str(y): int((grid.year_slice(y).stop - grid.year_slice(y).start) * grid.n_cells)
            for y in years_store
        },
        "aadf_source_year": {str(k): int(v) for k, v in tr["source_year"].items()},
    }
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary["positives_per_year"]))
    log("done")


if __name__ == "__main__":
    main()
