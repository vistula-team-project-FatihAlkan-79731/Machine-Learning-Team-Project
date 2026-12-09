"""Add a London borough name to every cell of ``docs/app/data/cells.json``.

The borough is the most frequent local authority of the collisions recorded in the cell; cells
without collisions take the borough of the nearest cell that has one.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = [
    "City of London",
    "Barking and Dagenham",
    "Barnet",
    "Bexley",
    "Brent",
    "Bromley",
    "Camden",
    "Croydon",
    "Ealing",
    "Enfield",
    "Greenwich",
    "Hackney",
    "Hammersmith and Fulham",
    "Haringey",
    "Harrow",
    "Havering",
    "Hillingdon",
    "Hounslow",
    "Islington",
    "Kensington and Chelsea",
    "Kingston upon Thames",
    "Lambeth",
    "Lewisham",
    "Merton",
    "Newham",
    "Redbridge",
    "Richmond upon Thames",
    "Southwark",
    "Sutton",
    "Tower Hamlets",
    "Waltham Forest",
    "Wandsworth",
    "Westminster",
]
CODE = {f"E090000{i + 1:02d}": n for i, n in enumerate(NAMES)}
CODE["EHEATHROW"] = "Hillingdon"


def main() -> None:
    path = ROOT / "docs" / "app" / "data" / "cells.json"
    cells = json.loads(path.read_text())
    col = pd.read_parquet(
        ROOT / "data" / "interim" / "collisions.parquet",
        columns=["cell", "local_authority_ons_district", "in_study_area"],
    )
    col = col[col["in_study_area"]]
    col["area"] = col["local_authority_ons_district"].map(CODE)
    mode = col.dropna(subset=["area"]).groupby("cell")["area"].agg(lambda s: s.mode().iat[0])
    xy = np.array([[c["lat"], c["lng"]] for c in cells])
    known = np.array([c["id"] in mode.index for c in cells])
    for i, c in enumerate(cells):
        if known[i]:
            c["area"] = mode[c["id"]]
        else:
            d = ((xy[known] - xy[i]) ** 2).sum(axis=1)
            c["area"] = mode[np.array([x["id"] for x in cells])[known][d.argmin()]]
    path.write_text(json.dumps(cells, separators=(",", ":")))
    write_boroughs(cells, path.with_name("boroughs.json"))
    print(pd.Series([c["area"] for c in cells]).value_counts().head())


def write_boroughs(cells: list[dict], out: Path) -> None:
    """Dissolve the hexagons of each borough into one outline with a label position."""
    from shapely.geometry import Polygon, mapping
    from shapely.ops import unary_union

    by: dict[str, list] = {}
    for c in cells:
        by.setdefault(c["area"], []).append(Polygon([(lng, lat) for lat, lng in c["b"]]))

    def rnd(o):
        if isinstance(o, float):
            return round(o, 4)
        if isinstance(o, (list, tuple)):
            return [rnd(x) for x in o]
        if isinstance(o, dict):
            return {k: rnd(v) for k, v in o.items()}
        return o

    feats = []
    for name, polys in by.items():
        u = unary_union([p.buffer(1e-6) for p in polys]).simplify(0.0008)
        lab = u.representative_point()
        feats.append(
            {
                "type": "Feature",
                "properties": {"name": name, "lat": round(lab.y, 4), "lng": round(lab.x, 4)},
                "geometry": rnd(mapping(u)),
            }
        )
    out.write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":"))
    )


if __name__ == "__main__":
    main()
