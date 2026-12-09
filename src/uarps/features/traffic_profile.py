"""Time-of-day and day-of-week traffic profile from DfT table TRA0307.

The profile ``omega[d, w]`` is a multiplier of the annual average daily flow (AADF):
``omega[d, w] = 7 * (share of weekly traffic in window w of weekday d)``.
Averaged over the seven days, the eight windows of a day sum to 1, so
``AADF * omega`` keeps both the within-day pattern and the weekday/weekend difference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def _hour_of(label) -> int | None:
    s = str(label).strip().lower()
    for sep in ["-", "to", "–"]:
        s = s.split(sep)[0].strip()
    s = s.replace(".", ":")
    if s[:2].isdigit():
        return int(s[:2])
    if s[:1].isdigit():
        return int(s[:1])
    return None


def parse_tra0307(path: str | Path) -> dict[int, np.ndarray]:
    """Return {year: (7, 24) hourly traffic indices, Monday..Sunday} from table TRA0307.

    The DfT table has one row per year and hour ("00:00 to 01:00") and one column per weekday.
    """
    path = Path(path)
    engine = "odf" if path.suffix == ".ods" else None
    raw = pd.read_excel(path, sheet_name="TRA0307", header=None, engine=engine)
    header_row = int(
        raw.index[
            raw.astype(str).apply(lambda r: r.str.strip().str.lower()).eq("monday").any(axis=1)
        ][0]
    )
    df = raw.iloc[header_row + 1 :].copy()
    df.columns = [str(c).strip().lower() for c in raw.iloc[header_row]]
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["hour"] = df["time of day"].map(_hour_of)
    df = df.dropna(subset=["year", "hour"])
    out = {}
    for year, g in df.groupby("year"):
        g = g.sort_values("hour")
        if len(g) != 24:
            continue
        out[int(year)] = g[DAYS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float).T
    if not out:
        raise ValueError(f"no complete year found in {path}")
    return out


def profile_from_hourly(hourly: np.ndarray, window_hours: int = 3) -> np.ndarray:
    """Convert (7, 24) weekly shares into the (7, 24/window_hours) AADF multiplier."""
    w = hourly.reshape(7, 24 // window_hours, window_hours).sum(axis=2)
    w = w / w.sum()
    return (7.0 * w).astype(np.float32)


def load_profile(interim: str | Path, window_hours: int = 3) -> dict[int, np.ndarray]:
    """{year: (7, 24 / window_hours) AADF multiplier}, cached as ``traffic_profile.csv``."""
    interim = Path(interim)
    cached = interim / "traffic_profile.csv"
    if not cached.exists():
        files = sorted(interim.glob("tra0307.*"))
        if not files:
            raise FileNotFoundError("TRA0307 file not found in " + str(interim))
        rows = []
        for year, hourly in parse_tra0307(files[0]).items():
            prof = profile_from_hourly(hourly / hourly.sum(), window_hours)
            for d, day in enumerate(DAYS):
                rows.append([year, day, *prof[d]])
        cols = ["year", "day"] + [f"w{i}" for i in range(24 // window_hours)]
        pd.DataFrame(rows, columns=cols).to_csv(cached, index=False)
    df = pd.read_csv(cached)
    wcols = [c for c in df.columns if c.startswith("w")]
    out = {}
    for year, g in df.groupby("year"):
        g = g.set_index("day").reindex(DAYS)
        out[int(year)] = g[wcols].to_numpy(dtype=np.float32)
    return out
