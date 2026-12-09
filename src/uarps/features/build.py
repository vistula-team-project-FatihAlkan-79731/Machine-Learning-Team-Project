"""Build the leakage-safe cell x window feature store.

Every feature for window ``t`` uses only information that is available before ``t``
starts, except the weather of the window itself, which in deployment would come from a
short-term forecast (see experiment E6 in the paper).

Storage layout (``data/processed/``):

* ``meta.json``                    feature names, cells, window grid, years
* ``X_<year>.f32``                 float32 memmap of shape ``(n_features, n_rows)``
* ``y_<year>.u1``                  uint8 labels of shape ``(n_rows,)``
* ``n_<year>.u1``                  collision counts per row (capped at 255)

Rows inside a year are ordered window-major: ``row = (t - t_year_start) * n_cells + c``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from uarps.features.solar import dark_share

WINDOWS_PER_DAY = 8
WINDOW_HOURS = 3
DAY = WINDOWS_PER_DAY
WEEK = 7 * DAY
YEAR = 365 * DAY


@dataclass
class Grid:
    cells: list[str]
    windows: pd.DatetimeIndex  # naive local window start times

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def n_windows(self) -> int:
        return len(self.windows)

    def year_slice(self, year: int) -> slice:
        idx = np.flatnonzero(self.windows.year == year)
        return slice(int(idx[0]), int(idx[-1]) + 1)


def make_grid(cells: Iterable[str], first_year: int, last_year: int) -> Grid:
    windows = pd.date_range(
        f"{first_year}-01-01 00:00", f"{last_year}-12-31 21:00", freq=f"{WINDOW_HOURS}h"
    )
    return Grid(list(cells), windows)


# ---------------------------------------------------------------------------
# Collision counts
# ---------------------------------------------------------------------------
def count_matrix(collisions: pd.DataFrame, grid: Grid) -> np.ndarray:
    """Collision counts per cell and window, shape (n_cells, n_windows)."""
    pos = {c: i for i, c in enumerate(grid.cells)}
    c_idx = collisions["cell"].map(pos)
    t_idx = np.floor((collisions["timestamp"] - grid.windows[0]) / pd.Timedelta(hours=WINDOW_HOURS))
    ok = c_idx.notna() & (t_idx >= 0) & (t_idx < grid.n_windows)
    n = np.zeros((grid.n_cells, grid.n_windows), dtype=np.int16)
    np.add.at(n, (c_idx[ok].astype(int).to_numpy(), t_idx[ok].astype(int).to_numpy()), 1)
    return n


# ---------------------------------------------------------------------------
# History features (Eqs. 5 and 6 of the paper)
# ---------------------------------------------------------------------------
def past_sum(n: np.ndarray, k: int) -> np.ndarray:
    """Sum of counts over the previous ``k`` windows, excluding the current one."""
    cs = np.zeros((n.shape[0], n.shape[1] + 1), dtype=np.int32)
    np.cumsum(n, axis=1, out=cs[:, 1:])
    t = np.arange(n.shape[1])
    lo = np.maximum(t - k, 0)
    return (cs[:, t] - cs[:, lo]).astype(np.float32)


def decayed(n: np.ndarray, half_life_windows: float) -> np.ndarray:
    """h[t] = sum_{tau<t} exp(-(t-tau)/kappa) N[tau], with kappa from the half-life."""
    kappa = half_life_windows / np.log(2.0)
    d = np.float32(np.exp(-1.0 / kappa))
    h = np.zeros(n.shape, dtype=np.float32)
    for t in range(1, n.shape[1]):
        h[:, t] = d * (h[:, t - 1] + n[:, t - 1])
    return h


def same_slot_rate(n: np.ndarray, weeks: int = 52) -> np.ndarray:
    """Mean count in the same window of the week over the previous ``weeks`` weeks."""
    out = np.zeros(n.shape, dtype=np.float32)
    for k in range(1, weeks + 1):
        lag = k * WEEK
        out[:, lag:] += n[:, :-lag]
    return out / weeks


def ring_weights(cells: list[str], k: int) -> sparse.csr_matrix:
    """Row-normalised adjacency over the k-ring (cells at distance 1..k, excluding itself)."""
    import h3

    pos = {c: i for i, c in enumerate(cells)}
    rows, cols = [], []
    for i, c in enumerate(cells):
        for nb in h3.grid_disk(c, k):
            j = pos.get(nb)
            if j is not None and j != i:
                rows.append(i)
                cols.append(j)
    w = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(cells), len(cells))
    )
    deg = np.asarray(w.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return sparse.diags(1.0 / deg).dot(w).tocsr().astype(np.float32)


# ---------------------------------------------------------------------------
# Calendar and time features
# ---------------------------------------------------------------------------
def time_features(
    windows: pd.DatetimeIndex,
    bank_holidays: set[pd.Timestamp],
    covid_periods: list[tuple[str, str]],
    lat: float = 51.5072,
    lon: float = -0.1276,
) -> dict[str, np.ndarray]:
    wod = (windows.hour // WINDOW_HOURS).to_numpy()
    month = windows.month.to_numpy() - 1
    dow = windows.dayofweek.to_numpy()
    covid = np.zeros(len(windows), dtype=np.float32)
    for a, b in covid_periods:
        covid[(windows >= pd.Timestamp(a)) & (windows < pd.Timestamp(b))] = 1.0
    return {
        "time_wod_sin": np.sin(2 * np.pi * wod / WINDOWS_PER_DAY).astype(np.float32),
        "time_wod_cos": np.cos(2 * np.pi * wod / WINDOWS_PER_DAY).astype(np.float32),
        "time_window_of_day": wod.astype(np.float32),
        "time_day_of_week": dow.astype(np.float32),
        "time_month_sin": np.sin(2 * np.pi * month / 12).astype(np.float32),
        "time_month_cos": np.cos(2 * np.pi * month / 12).astype(np.float32),
        "time_weekend": (dow >= 5).astype(np.float32),
        "time_bank_holiday": windows.normalize().isin(bank_holidays).astype(np.float32),
        "time_covid_restrictions": covid,
        "time_dark_share": dark_share(windows, lat, lon),
    }


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
def weather_point_features(hourly: pd.DataFrame, grid: Grid) -> dict[str, np.ndarray]:
    """Per point and window weather arrays of shape (n_points, n_windows)."""
    agg = {
        "precipitation": "sum",
        "snowfall": "sum",
        "temperature_2m": "mean",
        "wind_speed_10m": "max",
        "cloud_cover": "mean",
    }
    hourly = hourly.copy()
    # local clock times; duplicated autumn hours are averaged
    hourly = hourly.groupby(["point_id", "time"], as_index=False).mean(numeric_only=True)
    hourly["window"] = hourly["time"].dt.floor(f"{WINDOW_HOURS}h")
    win = hourly.groupby(["point_id", "window"]).agg(agg)
    points = sorted(hourly["point_id"].unique())
    out = {}
    for var in agg:
        tab = win[var].unstack("point_id").reindex(index=grid.windows, columns=points)
        tab = tab.interpolate(limit=2).ffill().bfill()
        out[var] = tab.to_numpy(dtype=np.float32).T  # (points, windows)
    p = out["precipitation"]
    prev = np.zeros_like(p)
    prev[:, 1:] = p[:, :-1]
    prev24 = np.zeros_like(p)
    for k in range(1, DAY + 1):
        prev24[:, k:] += p[:, :-k]
    out["precip_prev_window"] = prev
    out["precip_prev_24h"] = prev24
    return out


# ---------------------------------------------------------------------------
# Traffic exposure (Eq. 7)
# ---------------------------------------------------------------------------
def aadf_cell_year(aadf: pd.DataFrame, cells: list[str], years: list[int]) -> dict:
    """Per cell and year traffic attributes, taken from the PREVIOUS year's counts.

    Using year y-1 keeps the feature available in advance (AADF for year y is published
    in the following year). Missing years fall back to the latest earlier year.
    """
    df = aadf.copy()
    for col in [
        "all_motor_vehicles",
        "link_length_km",
        "all_hgvs",
        "pedal_cycles",
        "two_wheeled_motor_vehicles",
    ]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["link_length_km"] = df["link_length_km"].fillna(df["link_length_km"].median())
    df["vkm"] = df["all_motor_vehicles"] * df["link_length_km"]
    df["hgv_vkm"] = df.get("all_hgvs", 0) * df["link_length_km"]
    df["mc_vkm"] = df.get("two_wheeled_motor_vehicles", 0) * df["link_length_km"]
    df["cyc"] = df.get("pedal_cycles", 0)
    est = df.get("estimation_method", pd.Series("", index=df.index)).astype(str)
    df["estimated"] = est.str.lower().str.startswith("estim").astype(float)
    g = df.groupby(["year", "cell"]).agg(
        vkm=("vkm", "sum"),
        hgv=("hgv_vkm", "sum"),
        mc=("mc_vkm", "sum"),
        cyc=("cyc", "sum"),
        points=("count_point_id", "nunique"),
        est=("estimated", "mean"),
    )
    available = sorted(g.index.get_level_values(0).unique())
    pos = {c: i for i, c in enumerate(cells)}
    res = {
        k: np.zeros((len(cells), len(years)), dtype=np.float32)
        for k in ["vkm", "hgv_share", "mc_share", "cycles", "points", "est"]
    }
    for j, y in enumerate(years):
        src = [a for a in available if a <= y - 1]
        if not src:
            src = [available[0]]
        sub = g.loc[src[-1]]
        idx = sub.index.map(pos)
        ok = ~pd.isna(idx)
        ii = np.asarray(idx[ok], dtype=int)
        s = sub[ok]
        vkm = s["vkm"].to_numpy()
        res["vkm"][ii, j] = vkm
        with np.errstate(invalid="ignore", divide="ignore"):
            res["hgv_share"][ii, j] = np.nan_to_num(s["hgv"].to_numpy() / vkm)
            res["mc_share"][ii, j] = np.nan_to_num(s["mc"].to_numpy() / vkm)
        res["cycles"][ii, j] = s["cyc"].to_numpy()
        res["points"][ii, j] = s["points"].to_numpy()
        res["est"][ii, j] = s["est"].to_numpy()
    res["source_year"] = {
        y: (max([a for a in available if a <= y - 1], default=available[0])) for y in years
    }
    return res


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------
class FeatureStore:
    """Read access to the processed feature store."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        self.features: list[str] = self.meta["features"]
        self.cells: list[str] = self.meta["cells"]
        self.n_cells = len(self.cells)

    def n_rows(self, year: int) -> int:
        return int(self.meta["rows"][str(year)])

    def X(self, year: int) -> np.memmap:
        return np.memmap(
            self.root / f"X_{year}.f32",
            dtype=np.float32,
            mode="r",
            shape=(len(self.features), self.n_rows(year)),
        )

    def y(self, year: int) -> np.ndarray:
        return np.fromfile(self.root / f"y_{year}.u1", dtype=np.uint8)

    def counts(self, year: int) -> np.ndarray:
        return np.fromfile(self.root / f"n_{year}.u1", dtype=np.uint8)

    def rows(self, year: int, idx: np.ndarray, features: list[str] | None = None) -> np.ndarray:
        """Feature matrix (len(idx), n_features) for selected rows of one year."""
        X = self.X(year)
        cols = (
            range(len(self.features))
            if features is None
            else [self.features.index(f) for f in features]
        )
        return np.stack([np.asarray(X[j][idx]) for j in cols], axis=1)

    def block(self, year: int, start: int, stop: int, features: list[str] | None = None):
        X = self.X(year)
        cols = (
            range(len(self.features))
            if features is None
            else [self.features.index(f) for f in features]
        )
        return np.stack([np.asarray(X[j, start:stop]) for j in cols], axis=1)

    def cell_index(self, year: int, idx: np.ndarray) -> np.ndarray:
        return idx % self.n_cells

    def window_index(self, year: int, idx: np.ndarray) -> np.ndarray:
        """Global window index of rows (into meta['windows'])."""
        return self.meta["year_start"][str(year)] + idx // self.n_cells


def write_store(
    out: str | Path,
    grid: Grid,
    years: list[int],
    names: list[str],
    feature_arrays: Iterable[np.ndarray],
    n: np.ndarray,
) -> None:
    """Write features, given in the order of ``names``, directly into per-year memmaps.

    Each array has shape (cells, windows) or is broadcastable to it, e.g. (1, windows)
    for time features or (cells, 1) for static road features.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    slices = {y: grid.year_slice(y) for y in years}
    rows = {y: (s.stop - s.start) * grid.n_cells for y, s in slices.items()}
    stores = {
        y: np.memmap(out / f"X_{y}.f32", dtype=np.float32, mode="w+", shape=(len(names), r))
        for y, r in rows.items()
    }
    count = 0
    for j, arr in enumerate(feature_arrays):
        arr = np.asarray(arr, dtype=np.float32)
        full = np.broadcast_to(arr, (grid.n_cells, grid.n_windows))
        for y, s in slices.items():
            stores[y][j] = np.ascontiguousarray(full[:, s].T).ravel()
        count += 1
    if count != len(names):
        raise ValueError(f"expected {len(names)} feature arrays, got {count}")
    for y, s in slices.items():
        stores[y].flush()
        cnt = np.ascontiguousarray(n[:, s].T).ravel()
        (cnt > 0).astype(np.uint8).tofile(out / f"y_{y}.u1")
        np.minimum(cnt, 255).astype(np.uint8).tofile(out / f"n_{y}.u1")
    del stores
    meta = {
        "features": names,
        "cells": grid.cells,
        "years": years,
        "rows": {str(y): int(r) for y, r in rows.items()},
        "year_start": {str(y): int(s.start) for y, s in slices.items()},
        "first_window": str(grid.windows[0]),
        "n_windows": grid.n_windows,
        "window_hours": WINDOW_HOURS,
    }
    (out / "meta.json").write_text(json.dumps(meta))
