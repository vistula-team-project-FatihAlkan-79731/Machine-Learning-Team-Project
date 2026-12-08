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


def parse_tra0307(path: str | Path) -> np.ndarray:
    """Return a (7, 24) array of hourly traffic shares (Monday..Sunday) from TRA0307."""
    path = Path(path)
    engine = "odf" if path.suffix == ".ods" else None
    sheets = pd.read_excel(path, sheet_name=None, header=None, engine=engine)
    for _, df in sheets.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        values = df.astype(str).apply(lambda c: c.str.strip().str.lower())
        hit = np.argwhere(values.isin(DAYS).to_numpy())
        if len(hit) < 7:
            continue
        header_row = int(np.bincount(hit[:, 0]).argmax())
        header = values.iloc[header_row]
        day_cols = {d: header.index[header == d][0] for d in DAYS if (header == d).any()}
        if len(day_cols) < 7:
            continue
        body = df.iloc[header_row + 1 :]
        label_col = df.columns[0]
        table = np.full((7, 24), np.nan)
        for _, row in body.iterrows():
            h = _hour_of(row[label_col])
            if h is None or not 0 <= h <= 23:
                continue
            for i, d in enumerate(DAYS):
                v = pd.to_numeric(row[day_cols[d]], errors="coerce")
                if pd.notna(v) and np.isnan(table[i, h]):
                    table[i, h] = float(v)
        if np.isfinite(table).all():
            return table / table.sum()
    raise ValueError(f"could not find a 7 x 24 day/hour table in {path}")


def profile_from_hourly(hourly: np.ndarray, window_hours: int = 3) -> np.ndarray:
    """Convert (7, 24) weekly shares into the (7, 24/window_hours) AADF multiplier."""
    w = hourly.reshape(7, 24 // window_hours, window_hours).sum(axis=2)
    w = w / w.sum()
    return (7.0 * w).astype(np.float32)


def load_profile(interim: str | Path, window_hours: int = 3) -> np.ndarray:
    interim = Path(interim)
    cached = interim / "traffic_profile.csv"
    if cached.exists():
        return pd.read_csv(cached, index_col=0).to_numpy(dtype=np.float32)
    files = sorted(interim.glob("tra0307.*"))
    if not files:
        raise FileNotFoundError("TRA0307 file not found in " + str(interim))
    prof = profile_from_hourly(parse_tra0307(files[0]), window_hours)
    pd.DataFrame(
        prof, index=DAYS, columns=[f"w{i}" for i in range(prof.shape[1])]
    ).to_csv(cached)
    return prof
