"""Export the data files used by the interactive risk map in ``docs/app``.

Requires the outputs of ``run_experiments.py`` (calibrated 2024 LightGBM predictions and the
saved model). Usage: ``python scripts/export_app_data.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uarps.features.build import FeatureStore  # noqa: E402
from uarps.models.train import GROUPS, group_of  # noqa: E402

OUT = ROOT / "docs" / "app" / "data"
PREDS = ROOT / "data" / "predictions"
LABEL = {
    "B0_historical_rate": "B0 Historical rate",
    "B1_logistic_regression": "B1 Logistic regression",
    "B2_random_forest": "B2 Random forest",
    "B3_mlp": "B3 MLP",
    "B4_xgboost": "B4 XGBoost",
    "LightGBM": "LightGBM (proposed)",
}


def main() -> None:
    import h3
    import lightgbm as lgb

    OUT.mkdir(parents=True, exist_ok=True)
    store = FeatureStore(ROOT / "data" / "processed")
    C = store.n_cells
    p = np.load(PREDS / "LightGBM_2024_calibrated.npy").astype(np.float64)
    y = store.y(2024)

    # risk, quantised on a log scale into one byte per cell-window
    lo, hi = -5.0, float(np.log10(max(p.max(), 1e-4)))
    q = np.where(
        p < 1e-5,
        0,
        np.clip(np.round((np.log10(np.maximum(p, 1e-5)) - lo) / (hi - lo) * 255), 1, 255),
    ).astype(np.uint8)
    from PIL import Image

    # one row of pixels per 3-hour window, one column per cell (lossless greyscale PNG)
    Image.fromarray(q.reshape(-1, C), mode="L").save(OUT / "risk_2024.png", optimize=True)
    json.dump(np.flatnonzero(y).tolist(), open(OUT / "collisions_2024.json", "w"))

    # cells: geometry and static attributes
    interim = ROOT / "data" / "interim"
    road = pd.read_parquet(interim / "road_features.parquet").set_index("cell").reindex(store.cells)
    vkm_col = store.features.index("traffic_daily_vkm")
    vkm = np.asarray(store.X(2024)[vkm_col, :C])
    col = pd.read_parquet(interim / "collisions.parquet")
    col = col[col["in_study_area"] & col["timestamp"].dt.year.between(2018, 2022)]
    train_counts = col["cell"].value_counts()
    obs = y.reshape(-1, C).sum(axis=0)
    cells = []
    for i, c in enumerate(store.cells):
        lat, lng = h3.cell_to_latlng(c)
        r = road.loc[c]
        cells.append(
            {
                "id": c,
                "lat": round(lat, 5),
                "lng": round(lng, 5),
                "b": [[round(a, 5), round(b, 5)] for a, b in h3.cell_to_boundary(c)],
                "vkm": float(vkm[i]),
                "train_coll": int(train_counts.get(c, 0)),
                "obs2024": int(obs[i]),
                "road": {k: (None if pd.isna(v) else round(float(v), 3)) for k, v in r.items()},
            }
        )
    json.dump(cells, open(OUT / "cells.json", "w"), separators=(",", ":"))

    # SHAP group contributions for the top 0.1% cell-windows of 2024
    booster = lgb.Booster(model_file=str(PREDS / "lightgbm_model.txt"))
    top = np.argsort(-p)[: int(0.001 * len(p))]
    top.sort()
    shap_out = {}
    groups = [g for g in GROUPS if any(group_of(f) == g for f in store.features)]
    gidx = {g: [j for j, f in enumerate(store.features) if group_of(f) == g] for g in groups}
    for a in range(0, len(top), 20000):
        idx = top[a : a + 20000]
        X = store.rows(2024, idx)
        contrib = booster.predict(X, pred_contrib=True)[:, :-1]
        for k, row in zip(idx, contrib, strict=True):
            shap_out[int(k)] = [round(float(row[gidx[g]].sum()), 3) for g in groups]
    json.dump(shap_out, open(OUT / "shap_top.json", "w"), separators=(",", ":"))

    e1 = json.loads((ROOT / "results" / "metrics" / "e1_model_comparison.json").read_text())
    models = [
        {
            "name": LABEL[m],
            "pr_auc": e1[m]["2024"]["pr_auc"],
            "roc_auc": e1[m]["2024"]["roc_auc"],
            "recall_at_5pct": e1[m]["2024"]["recall_at_5pct"],
            "brier": e1[m]["2024"]["brier"],
        }
        for m in LABEL
        if m in e1
    ]
    meta = {
        "q_lo": lo,
        "q_hi": hi,
        "groups": groups,
        "alert_threshold": float(np.quantile(p, 0.95)),
        "color_max": float(np.quantile(p, 0.999)),
        "positive_rate_pct": f"{100 * y.mean():.2f}%",
        "models": models,
        "metrics": e1["LightGBM"]["2024"],
        "repo": "https://github.com/vistula-team-project-FatihAlkan-79731/Machine-Learning-Team-Project",
    }
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
    sizes = {f.name: f"{f.stat().st_size / 1e6:.1f} MB" for f in OUT.iterdir()}
    print(sizes)


if __name__ == "__main__":
    main()
