"""Approximate solar elevation (NOAA formulas), used for the darkness feature.

The darkness feature replaces the police-recorded ``light_conditions`` attribute, which
exists only for collisions and is recorded after the event (gap G1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def solar_elevation(times_utc: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Solar elevation angle in degrees for UTC timestamps at one location.

    Accuracy is about 0.5 degrees, which is sufficient for a day / twilight / night flag.
    """
    t = pd.DatetimeIndex(times_utc)
    doy = t.dayofyear.to_numpy()
    hour = (t.hour + t.minute / 60.0 + t.second / 3600.0).to_numpy()
    gamma = 2.0 * np.pi / 365.0 * (doy - 1 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )
    true_solar_minutes = hour * 60.0 + eqtime + 4.0 * lon
    hour_angle = np.radians(true_solar_minutes / 4.0 - 180.0)
    lat_r = np.radians(lat)
    cos_zenith = np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(hour_angle)
    return 90.0 - np.degrees(np.arccos(np.clip(cos_zenith, -1.0, 1.0)))


def dark_share(
    window_starts_local: pd.DatetimeIndex,
    lat: float,
    lon: float,
    window_hours: int = 3,
    timezone: str = "Europe/London",
    threshold_deg: float = -0.833,
    step_minutes: int = 15,
) -> np.ndarray:
    """Share of each window during which the sun is below the horizon (0 = daylight, 1 = dark)."""
    starts = pd.DatetimeIndex(window_starts_local)
    offsets = np.arange(0, window_hours * 60, step_minutes)
    shares = np.zeros(len(starts), dtype=np.float32)
    for off in offsets:
        local = starts + pd.Timedelta(minutes=int(off) + step_minutes / 2)
        utc = local.tz_localize(timezone, ambiguous="NaT", nonexistent="shift_forward")
        utc = utc.tz_convert("UTC").tz_localize(None)
        utc = pd.DatetimeIndex(np.where(utc.isna(), local - pd.Timedelta(hours=1), utc))
        elev = solar_elevation(utc, lat, lon)
        shares += (elev < threshold_deg).astype(np.float32)
    return shares / len(offsets)
