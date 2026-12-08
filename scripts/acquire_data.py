"""Download all raw data sources and build the static per-cell tables.

This script needs internet access. It is run by the GitHub Actions workflow
``.github/workflows/data.yml``, which stores the outputs on the ``data-cache``
branch so that every team member can work with exactly the same data.

Outputs (in ``data/interim/``):

* ``cells.parquet``            H3 resolution-8 cells covering Greater London
* ``collisions.parquet``       cleaned STATS19 collisions in London (all years)
* ``weather_hourly.parquet``   hourly Open-Meteo weather per grid point
* ``weather_points.parquet``   grid points and the cells assigned to them
* ``aadf.parquet``             DfT AADF count points in London (all years)
* ``road_features.parquet``    OpenStreetMap road and POI features per cell
* ``tra0307.*``                DfT time-of-day traffic profile (original file)
* ``manifest.json``            what was downloaded, when, and row counts

Usage: ``python scripts/acquire_data.py [--only stats19 weather traffic osm]``
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uarps.config import load_config  # noqa: E402
from uarps.data import stats19  # noqa: E402

OUT = ROOT / "data" / "interim"
RAW = ROOT / "data" / "raw"
HEADERS = {"User-Agent": "Machine-Learning-Team-Project (Vistula University student project)"}
YEARS = list(range(2017, 2026))  # 2017 = warm-up year for history features, 2025 = extra check
MANIFEST: dict = {"created_utc": datetime.now(UTC).isoformat(timespec="seconds"), "sources": {}}


def log(msg: str) -> None:
    print(f"[{datetime.now(UTC):%H:%M:%S}] {msg}", flush=True)


def get(url: str, retries: int = 5, **kwargs) -> requests.Response:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=300, **kwargs)
            if r.status_code == 429:
                wait = 70 * (attempt + 1)
                log(f"429 rate limit, waiting {wait}s")
                time.sleep(wait)
                continue
            return r
        except requests.RequestException as exc:
            log(f"request error {exc!r}, retry {attempt + 1}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


# ---------------------------------------------------------------------------
# Study area and grid
# ---------------------------------------------------------------------------
def build_cells(cfg: dict) -> pd.DataFrame:
    import h3
    import osmnx as ox

    log("geocoding Greater London boundary")
    boundary = ox.geocode_to_gdf("Greater London, United Kingdom")
    geom = boundary.geometry.iloc[0]
    RAW.mkdir(parents=True, exist_ok=True)
    boundary[["geometry"]].to_file(RAW / "london_boundary.geojson", driver="GeoJSON")

    res = cfg["grid"]["h3_resolution"]
    cells = sorted(h3.geo_to_cells(geom.__geo_interface__, res))
    lat, lng = zip(*[h3.cell_to_latlng(c) for c in cells], strict=True)
    df = pd.DataFrame({"cell": cells, "lat": lat, "lng": lng})
    df["parent6"] = [h3.cell_to_parent(c, cfg["grid"]["spatial_block_resolution"]) for c in cells]
    df.to_parquet(OUT / "cells.parquet", index=False)
    MANIFEST["sources"]["cells"] = {"n_cells": len(df), "resolution": res}
    log(f"{len(df)} H3 cells")
    return df


# ---------------------------------------------------------------------------
# STATS19 collisions
# ---------------------------------------------------------------------------
def _all_years_collision_url() -> str | None:
    """Find the 'Collisions - 1979 - Latest Published Year' file via the GOV.UK content API."""
    for page in ["statistical-data-sets/road-safety-open-data", "statistics/road-safety-data"]:
        try:
            js = get(f"https://www.gov.uk/api/content/government/{page}").json()
        except Exception:  # noqa: BLE001
            continue
        urls = re.findall(r"https://[^\"\\]+\.csv", json.dumps(js))
        hits = [u for u in urls if "collision" in u and "1979" in u]
        if hits:
            return hits[0]
    return None


def _filter_frame(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.rename(columns={k: v for k, v in stats19.COLUMN_ALIASES.items() if k in df.columns})
    keep = [c for c in stats19.KEEP_COLUMNS if c in df.columns]
    optional = ["enhanced_collision_severity", "local_authority_ons_district"]
    extra = [c for c in optional if c in df]
    return stats19.filter_police_forces(df[keep + extra], cfg["study_area"]["police_forces"])


def acquire_stats19(cfg: dict, cells: pd.DataFrame) -> None:
    import h3

    frames, got, missing = [], [], []
    for year in YEARS:
        url = stats19.URL_TEMPLATE.format(year=year)
        r = get(url)
        if r.status_code != 200:
            log(f"STATS19 {year}: HTTP {r.status_code}, will use the 1979-latest file")
            missing.append(year)
            continue
        df = pd.read_csv(io.BytesIO(r.content), low_memory=False)
        log(f"STATS19 {year}: {len(df)} GB collisions, columns {len(df.columns)}")
        frames.append(_filter_frame(df, cfg))
        got.append(year)
    if missing:
        url = _all_years_collision_url()
        log(f"1979-latest collision file: {url}")
        if url:
            path = RAW / "collisions_1979_latest.csv"
            RAW.mkdir(parents=True, exist_ok=True)
            with requests.get(url, headers=HEADERS, stream=True, timeout=600) as resp:
                resp.raise_for_status()
                with open(path, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 22):
                        fh.write(chunk)
            log(f"downloaded {path.stat().st_size / 1e9:.2f} GB")
            for chunk in pd.read_csv(path, chunksize=500_000, low_memory=False):
                chunk = chunk.rename(
                    columns={k: v for k, v in stats19.COLUMN_ALIASES.items() if k in chunk}
                )
                yc = "collision_year" if "collision_year" in chunk else None
                if yc is None:
                    continue
                sub = chunk[pd.to_numeric(chunk[yc], errors="coerce").isin(missing)]
                if len(sub):
                    frames.append(_filter_frame(sub, cfg))
            got += missing
            path.unlink()
            MANIFEST["sources"]["stats19_all_years_url"] = url
    data = stats19.clean_collisions(pd.concat(frames, ignore_index=True))
    data["cell"] = [
        h3.latlng_to_cell(a, b, cfg["grid"]["h3_resolution"])
        for a, b in zip(data["latitude"], data["longitude"], strict=True)
    ]
    data["in_study_area"] = data["cell"].isin(set(cells["cell"]))
    for col in data.columns:
        if data[col].dtype == object and col not in {"cell", "collision_index", "date", "time"}:
            data[col] = data[col].astype(str)
    data.to_parquet(OUT / "collisions.parquet", index=False)
    counts = data.groupby(data["timestamp"].dt.year).size().to_dict()
    MANIFEST["sources"]["stats19"] = {
        "years": got,
        "rows": len(data),
        "rows_per_year": {int(k): int(v) for k, v in counts.items()},
        "in_study_area_share": float(data["in_study_area"].mean()),
        "url_template": stats19.URL_TEMPLATE,
    }
    log(f"STATS19 London: {len(data)} collisions, per year {counts}")


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
WEATHER_VARS = [
    "temperature_2m",
    "precipitation",
    "rain",
    "snowfall",
    "cloud_cover",
    "wind_speed_10m",
]


def acquire_weather(cfg: dict, cells: pd.DataFrame, spacing: float = 0.15) -> None:
    from uarps.data.weather import point_grid

    pts = point_grid(cfg["study_area"]["bbox"], spacing)
    log(f"weather: {len(pts)} grid points")
    part_dir = OUT / "weather_parts"
    part_dir.mkdir(exist_ok=True)
    periods = [
        (f"{a}-01-01", f"{min(a + 2, YEARS[-1])}-12-31") for a in range(YEARS[0], YEARS[-1] + 1, 3)
    ]
    for row in pts.itertuples(index=False):
        for start, end in periods:
            part = part_dir / f"p{row.point_id:02d}_{start[:4]}.parquet"
            if part.exists():
                continue
            params = {
                "latitude": row.latitude,
                "longitude": row.longitude,
                "start_date": start,
                "end_date": end,
                "hourly": ",".join(WEATHER_VARS),
                "timezone": cfg["time"]["timezone"],
            }
            for attempt in range(8):
                try:
                    r = requests.get(
                        "https://archive-api.open-meteo.com/v1/archive",
                        params=params,
                        headers=HEADERS,
                        timeout=(20, 90),
                    )
                    if r.status_code == 200:
                        break
                    log(f"point {row.point_id} {start[:4]}: HTTP {r.status_code} {r.text[:150]}")
                except requests.RequestException as exc:
                    log(
                        f"point {row.point_id} {start[:4]}: {type(exc).__name__}, "
                        f"retry {attempt + 1}"
                    )
                time.sleep(30 + 30 * attempt)
            else:
                raise RuntimeError(f"weather point {row.point_id} {start} failed")
            df = pd.DataFrame(r.json()["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            df.insert(0, "point_id", row.point_id)
            df.to_parquet(part, index=False)
            log(f"point {row.point_id} {start[:4]}-{end[:4]}: {len(df)} hours")
            time.sleep(8)
    frames = [pd.read_parquet(p) for p in sorted(part_dir.glob("p*.parquet"))]
    hourly = pd.concat(frames, ignore_index=True)
    for c in WEATHER_VARS:
        hourly[c] = hourly[c].astype("float32")
    hourly.to_parquet(OUT / "weather_hourly.parquet", index=False)

    # nearest grid point for every cell
    p_lat, p_lng = pts["latitude"].to_numpy(), pts["longitude"].to_numpy()
    d = (cells["lat"].to_numpy()[:, None] - p_lat[None, :]) ** 2 + (
        (cells["lng"].to_numpy()[:, None] - p_lng[None, :]) * np.cos(np.radians(51.5))
    ) ** 2
    mapping = cells[["cell"]].copy()
    mapping["point_id"] = pts["point_id"].to_numpy()[d.argmin(axis=1)]
    pts.to_parquet(OUT / "weather_points.parquet", index=False)
    mapping.to_parquet(OUT / "weather_cell_point.parquet", index=False)
    MANIFEST["sources"]["weather"] = {
        "points": len(pts),
        "spacing_deg": spacing,
        "variables": WEATHER_VARS,
        "rows": len(hourly),
        "api": "https://archive-api.open-meteo.com/v1/archive",
    }


# ---------------------------------------------------------------------------
# Traffic counts (AADF) and TRA0307
# ---------------------------------------------------------------------------
def _find_links(url: str, pattern: str) -> list[str]:
    r = get(url)
    links = re.findall(r'href="([^"]+)"', r.text)
    found = [requests.compat.urljoin(url, h) for h in links if re.search(pattern, h, re.I)]
    return list(dict.fromkeys(found))


def acquire_traffic(cfg: dict, cells: pd.DataFrame) -> None:
    import h3

    links = _find_links("https://roadtraffic.dft.gov.uk/downloads", r"aadf")
    log(f"AADF links found: {links}")
    MANIFEST["sources"]["aadf_links_found"] = links
    aadf = None
    # prefer the London region file, then the full GB file
    ordered = sorted(links, key=lambda u: (0 if "region_id_6" in u else 1, "direction" in u))
    for link in ordered:
        if "direction" in link:
            continue
        r = get(link)
        if r.status_code != 200:
            continue
        content = r.content
        if link.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                name = [n for n in z.namelist() if n.endswith(".csv")][0]
                content = z.read(name)
        df = pd.read_csv(io.BytesIO(content), low_memory=False)
        df.columns = [c.strip().lower() for c in df.columns]
        if "region_name" in df and "all_motor_vehicles" in df:
            aadf = df[df["region_name"] == "London"].copy()
            MANIFEST["sources"]["aadf"] = {"url": link}
            break
    if aadf is None:  # fall back to the JSON API
        log("falling back to the DfT AADF API")
        rows, page = [], 1
        while True:
            r = get(
                "https://roadtraffic.dft.gov.uk/api/average-annual-daily-flow",
                params={"filter[region_id]": 6, "page[size]": 1000, "page[number]": page},
            )
            js = r.json()
            data = js.get("data", [])
            rows += data
            if not data or page >= js.get("last_page", page):
                break
            page += 1
        aadf = pd.DataFrame(rows)
        aadf.columns = [c.strip().lower() for c in aadf.columns]
        MANIFEST["sources"]["aadf"] = {"url": "api/average-annual-daily-flow region 6"}
    aadf = aadf[aadf["year"].between(YEARS[0] - 1, YEARS[-1])]
    aadf["cell"] = [
        h3.latlng_to_cell(a, b, cfg["grid"]["h3_resolution"])
        for a, b in zip(aadf["latitude"], aadf["longitude"], strict=True)
    ]
    for col in aadf.columns:
        if aadf[col].dtype == object and col != "cell":
            aadf[col] = aadf[col].astype(str)
    aadf.to_parquet(OUT / "aadf.parquet", index=False)
    MANIFEST["sources"]["aadf"].update(
        {"rows": len(aadf), "count_points": int(aadf["count_point_id"].nunique())}
    )
    log(f"AADF London: {len(aadf)} rows")

    # TRA0307 via the GOV.UK content API
    try:
        api = get(
            "https://www.gov.uk/api/content/government/statistical-data-sets/road-traffic-estimates-tra"
        )
        text = json.dumps(api.json())
        urls = re.findall(r"https://assets\.publishing\.service\.gov\.uk/[^\"]+", text)
        tra = [u for u in urls if "tra0307" in u.lower()]
        log(f"TRA0307 links: {tra}")
        if tra:
            r = get(tra[0])
            suffix = Path(tra[0]).suffix or ".ods"
            (OUT / f"tra0307{suffix}").write_bytes(r.content)
            MANIFEST["sources"]["tra0307"] = {"url": tra[0]}
    except Exception as exc:  # noqa: BLE001
        log(f"TRA0307 failed: {exc!r}")
        MANIFEST["sources"]["tra0307"] = {"error": repr(exc)}


# ---------------------------------------------------------------------------
# OpenStreetMap road and POI features per cell
# ---------------------------------------------------------------------------
DRIVE_CLASSES = (
    "motorway,motorway_link,trunk,trunk_link,primary,primary_link,secondary,secondary_link,"
    "tertiary,tertiary_link,unclassified,residential,living_street,road"
)
GEOFABRIK = (
    "https://download.geofabrik.de/europe/united-kingdom/england/greater-london-latest.osm.pbf"
)


def acquire_osm(cfg: dict, cells: pd.DataFrame) -> None:
    """Road network and POIs from the Geofabrik Greater London extract (OSMnx + osmium-tool).

    The public Overpass servers refused the citywide queries, so a fixed extract is used, which
    also makes the snapshot reproducible.
    """
    import subprocess

    import h3
    import osmnx as ox

    res = cfg["grid"]["h3_resolution"]
    work = RAW / "osm"
    work.mkdir(parents=True, exist_ok=True)
    pbf = work / "greater-london-latest.osm.pbf"
    log(f"downloading {GEOFABRIK}")
    with requests.get(GEOFABRIK, headers=HEADERS, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        last_modified = resp.headers.get("Last-Modified")
        with open(pbf, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 22):
                fh.write(chunk)
    log(f"extract {pbf.stat().st_size / 1e6:.0f} MB, last modified {last_modified}")

    def osmium(*args):
        subprocess.run(["osmium", *args, "--overwrite"], check=True)

    roads = work / "roads.osm"
    pois_xml = work / "pois.osm"
    osmium("tags-filter", str(pbf), f"w/highway={DRIVE_CLASSES}", "-o", str(roads))
    osmium(
        "tags-filter",
        str(pbf),
        "nwr/highway=traffic_signals,crossing,bus_stop",
        "nwr/junction=roundabout",
        "nwr/amenity=school,pub,bar,nightclub,fuel",
        "nwr/shop",
        "-o",
        str(pois_xml),
    )
    log("building drive network with OSMnx")
    g = ox.graph_from_xml(roads, simplify=True, retain_all=True)
    nodes, edges = ox.graph_to_gdfs(g)
    if "street_count" not in nodes:
        counts = ox.stats.count_streets_per_node(g)
        nodes["street_count"] = nodes.index.map(counts).fillna(0)
    log(f"network: {len(nodes)} nodes, {len(edges)} edges")

    feats = cells[["cell"]].set_index("cell")
    # junctions (3 or more streets) per cell
    nodes["cell"] = [
        h3.latlng_to_cell(y, x, res) for y, x in zip(nodes["y"], nodes["x"], strict=True)
    ]
    feats["junctions"] = nodes[nodes["street_count"] >= 3].groupby("cell").size()
    if "highway" in nodes:
        signals = nodes[nodes["highway"] == "traffic_signals"]
        feats["traffic_signals"] = signals.groupby("cell").size()

    # road length per class, using the edge midpoint
    mid = edges.geometry.interpolate(0.5, normalized=True)
    edges["cell"] = [h3.latlng_to_cell(p.y, p.x, res) for p in mid]
    hw = edges["highway"].apply(lambda h: h[0] if isinstance(h, list) else h).astype(str)
    hw = hw.str.replace("_link", "", regex=False)
    edges["hw"] = hw
    road_classes = [
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "residential",
        "unclassified",
    ]
    for cls in road_classes:
        feats[f"road_km_{cls}"] = edges[edges["hw"] == cls].groupby("cell")["length"].sum() / 1000
    feats["road_km_total"] = edges.groupby("cell")["length"].sum() / 1000

    def speed_mph(v) -> float:
        v = v[0] if isinstance(v, list) else v
        if not isinstance(v, str):
            return np.nan
        m = re.match(r"(\d+)", v)
        return float(m.group(1)) if m else np.nan

    if "maxspeed" in edges:
        edges["mph"] = edges["maxspeed"].apply(speed_mph)
        e20 = edges[edges["mph"] <= 20]
        feats["share_20mph"] = (
            e20.groupby("cell")["length"].sum() / edges.groupby("cell")["length"].sum()
        )
        feats["maxspeed_tagged_share"] = (
            edges[edges["mph"].notna()].groupby("cell")["length"].sum()
            / edges.groupby("cell")["length"].sum()
        )

    # points of interest and road furniture
    tags = {
        "highway": ["traffic_signals", "crossing", "bus_stop"],
        "junction": ["roundabout"],
        "amenity": ["school", "pub", "bar", "nightclub", "fuel"],
        "shop": True,
    }
    pois = ox.features_from_xml(pois_xml, tags=tags)
    cent = pois.geometry.representative_point()
    pois["cell"] = [h3.latlng_to_cell(p.y, p.x, res) for p in cent]

    def count(mask: pd.Series) -> pd.Series:
        return pois[mask.fillna(False)].groupby("cell").size()

    hw_p = pois.get("highway", pd.Series(index=pois.index, dtype=object))
    am = pois.get("amenity", pd.Series(index=pois.index, dtype=object))
    feats["crossings"] = count(hw_p == "crossing")
    feats["bus_stops"] = count(hw_p == "bus_stop")
    feats["signals_poi"] = count(hw_p == "traffic_signals")
    feats["roundabouts"] = count(pois.get("junction", pd.Series(index=pois.index)) == "roundabout")
    feats["schools"] = count(am == "school")
    feats["pubs_bars"] = count(am.isin(["pub", "bar", "nightclub"]))
    feats["fuel"] = count(am == "fuel")
    feats["shops"] = count(pois.get("shop", pd.Series(index=pois.index)).notna())

    feats = feats.fillna(0.0).astype("float32").reset_index()
    feats.to_parquet(OUT / "road_features.parquet", index=False)
    MANIFEST["sources"]["osm"] = {
        "nodes": len(nodes),
        "edges": len(edges),
        "pois": len(pois),
        "features": [c for c in feats.columns if c != "cell"],
        "osmnx": ox.__version__,
        "extract": GEOFABRIK,
        "extract_last_modified": last_modified,
    }
    log(f"OSM features for {len(feats)} cells")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=["stats19", "traffic", "osm", "weather"])
    args = parser.parse_args()
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    old = OUT / "manifest.json"
    if old.exists():
        previous = json.loads(old.read_text())
        MANIFEST["sources"] = previous.get("sources", {})
        MANIFEST["previous_runs"] = previous.get("previous_runs", []) + [
            previous.get("created_utc")
        ]
        for k in [k for k in MANIFEST["sources"] if k.endswith("_error")]:
            MANIFEST["sources"].pop(k)
    cells = build_cells(cfg)
    steps = {
        "stats19": acquire_stats19,
        "traffic": acquire_traffic,
        "osm": acquire_osm,
        "weather": acquire_weather,
    }
    failed = []
    for name in args.only:
        try:
            steps[name](cfg, cells)
        except Exception as exc:  # noqa: BLE001
            log(f"STEP {name} FAILED: {exc!r}")
            MANIFEST["sources"][f"{name}_error"] = repr(exc)
            failed.append(name)
    (OUT / "manifest.json").write_text(json.dumps(MANIFEST, indent=2, default=str))
    log(f"done; failed steps: {failed}")


if __name__ == "__main__":
    main()
