"""Create the EDA and result figures and the LaTeX tables used in the paper.

Usage: ``python scripts/make_figures.py`` (after build_features.py and run_experiments.py)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import precision_recall_curve  # noqa: E402

from uarps.features import build  # noqa: E402
from uarps.features.build import FeatureStore  # noqa: E402
from uarps.models.calibration import RiskCalibrator  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
MODEL_LABEL = {
    "B0_historical_rate": "B0 Historical rate",
    "B1_logistic_regression": "B1 Logistic reg.",
    "B2_random_forest": "B2 Random forest",
    "B3_mlp": "B3 MLP",
    "B4_xgboost": "B4 XGBoost",
    "LightGBM": "LightGBM (proposed)",
}
COLORS = {
    "B0_historical_rate": "#9e9e9e",
    "B1_logistic_regression": "#8c6d31",
    "B2_random_forest": "#6b8e23",
    "B3_mlp": "#7b4fa0",
    "B4_xgboost": "#2a7ab9",
    "LightGBM": "#c0392b",
}


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def polys(cells: list[str]):
    import h3

    return [np.array([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells]


def cell_map(ax, cells, values, cmap="viridis", vmax=None, label=""):
    pc = PolyCollection(polys(cells), array=np.asarray(values), cmap=cmap, edgecolors="none")
    if vmax is not None:
        pc.set_clim(0, vmax)
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect(1 / np.cos(np.radians(51.5)))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = plt.colorbar(pc, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label(label)
    return pc


def morans_i(x: np.ndarray, w, perms: int = 999, seed: int = 0) -> tuple[float, float]:
    """Global Moran's I with a permutation p-value; w is a row-standardised sparse matrix."""
    z = x - x.mean()
    i_obs = float(z @ (w @ z) / (z @ z))
    rng = np.random.default_rng(seed)
    sims = np.array(
        [(zp @ (w @ zp)) / (zp @ zp) for zp in (rng.permutation(z) for _ in range(perms))]
    )
    p = (1 + np.sum(sims >= i_obs)) / (perms + 1)
    return i_obs, float(p)


# ---------------------------------------------------------------------------
def eda(store: FeatureStore, interim: Path, out: Path) -> dict:
    col = pd.read_parquet(interim / "collisions.parquet")
    col = col[col["in_study_area"]]
    col["year"] = col["timestamp"].dt.year
    summary = load(store.root / "summary.json")
    stats = {}

    # collisions and positive rate per year
    years = sorted(int(y) for y in summary["collisions_per_year"])
    coll = [summary["collisions_per_year"][str(y)] for y in years]
    posr = [summary["positives_per_year"][str(y)] / (store.n_cells * 2920) for y in years]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.bar(years, coll, color="#2a7ab9")
    ax.set_ylabel("Collisions in study area")
    ax2 = ax.twinx()
    ax2.plot(years, np.array(posr) * 100, "o-", color="#c0392b", ms=3)
    ax2.set_ylabel("Positive cell-windows (%)", color="#c0392b")
    ax2.spines["right"].set_visible(True)
    ax.set_xticks(years)
    ax.tick_params(axis="x", rotation=45)
    fig.savefig(out / "eda_collisions_per_year.pdf")
    plt.close(fig)
    stats["collisions_per_year"] = dict(zip(years, coll, strict=True))
    stats["positive_rate_per_year"] = dict(zip(years, posr, strict=True))

    # weekday x hour heatmap (training years)
    tr = col[col["year"].between(2018, 2022)]
    tab = pd.crosstab(tr["timestamp"].dt.dayofweek, tr["timestamp"].dt.hour)
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    im = ax.imshow(tab.to_numpy(), aspect="auto", cmap="magma")
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}" for h in range(0, 24, 3)])
    ax.set_xlabel("Hour of day")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.01).set_label("Collisions 2018-2022")
    fig.savefig(out / "eda_weekday_hour.pdf")
    plt.close(fig)
    stats["peak_hour"] = int(tr["timestamp"].dt.hour.value_counts().idxmax())

    # map of collisions per cell and Moran's I
    counts = tr["cell"].value_counts().reindex(store.cells).fillna(0).to_numpy()
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    cell_map(
        ax,
        store.cells,
        counts,
        cmap="inferno",
        vmax=np.quantile(counts, 0.99),
        label="Collisions per cell, 2018-2022",
    )
    fig.savefig(out / "eda_collision_map.pdf")
    plt.close(fig)
    w = build.ring_weights(store.cells, 1)
    i, p = morans_i(counts.astype(float), w)
    stats["morans_i"] = i
    stats["morans_p"] = p
    stats["cells_without_collision_2018_2022"] = int((counts == 0).sum())
    stats["share_top10pct_cells"] = float(
        np.sort(counts)[::-1][: len(counts) // 10].sum() / counts.sum()
    )
    # police-recorded conditions (EDA only)
    for a in ["light_conditions", "road_surface_conditions", "weather_conditions"]:
        if a in col:
            stats[f"{a}_distribution"] = (
                col[a].astype(str).value_counts(normalize=True).head(6).round(4).to_dict()
            )
    return stats


# ---------------------------------------------------------------------------
def results_figures(store: FeatureStore, res: Path, preds: Path, out: Path) -> None:
    models = load(res / "metrics" / "models.json") or {}
    yt = store.y(2024)
    yv = store.y(2023)
    cal = {}
    for m in MODEL_LABEL:
        f = preds / f"{m}_2024.npy"
        if not f.exists():
            continue
        c = RiskCalibrator(beta=models[m]["beta_effective"]).fit(
            np.load(preds / f"{m}_2023.npy"), yv
        )
        cal[m] = c.transform(np.load(f))

    # precision-recall curves and capture curve
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for m, p in cal.items():
        pr, rc, _ = precision_recall_curve(yt, p)
        step = max(1, len(pr) // 4000)
        axes[0].plot(
            rc[::step],
            pr[::step],
            color=COLORS[m],
            lw=1.6 if m == "LightGBM" else 1,
            label=MODEL_LABEL[m],
        )
        order = np.argsort(-p, kind="stable")
        cum = np.cumsum(yt[order]) / yt.sum()
        ks = np.linspace(0, 0.2, 201)
        idx = np.maximum((ks * len(p)).astype(int) - 1, 0)
        axes[1].plot(ks * 100, cum[idx], color=COLORS[m], lw=1.6 if m == "LightGBM" else 1)
    axes[0].axhline(yt.mean(), color="k", ls=":", lw=0.8, label="Random")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-3, 0.5)
    axes[0].set_xlim(0, 1)
    axes[0].legend(frameon=False, ncol=1, fontsize=7)
    axes[1].plot([0, 20], [0, 0.2], "k:", lw=0.8)
    axes[1].set_xlabel("Share of cell-windows flagged (%)")
    axes[1].set_ylabel("Share of collision windows captured")
    fig.savefig(out / "res_pr_and_capture.pdf")
    plt.close(fig)

    # reliability diagram
    e7 = load(res / "metrics" / "e7_calibration.json")
    if e7 and "LightGBM" in e7:
        fig, ax = plt.subplots(figsize=(3.3, 2.4))
        for key, lab, st in [
            ("uncalibrated", "Uncalibrated", "s--"),
            ("prior_corrected", "Prior correction", "^-."),
            ("isotonic", "Prior + isotonic", "o-"),
        ]:
            d = e7["LightGBM"][key]
            ax.plot(
                d["mean_pred"], d["obs_rate"], st, ms=3, lw=1, label=f"{lab} (ECE {d['ece']:.4f})"
            )
        lim = (
            max(
                max(e7["LightGBM"]["isotonic"]["obs_rate"]),
                max(e7["LightGBM"]["prior_corrected"]["mean_pred"]),
            )
            * 1.1
        )
        ax.plot([0, lim], [0, lim], "k:", lw=0.8)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("Mean predicted probability (decile)")
        ax.set_ylabel("Observed frequency")
        ax.legend(frameon=False)
        fig.savefig(out / "res_reliability.pdf")
        plt.close(fig)

    # SHAP
    e8 = load(res / "metrics" / "e8_shap.json")
    if e8:
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 2]})
        g = e8["group_mean_abs_shap"]
        axes[0].barh(list(g)[::-1], list(g.values())[::-1], color="#2a7ab9")
        axes[0].set_xlabel("Sum of mean |SHAP| (log-odds)")
        top = list(e8["mean_abs_shap"].items())[:15]
        axes[1].barh([k for k, _ in top][::-1], [v for _, v in top][::-1], color="#c0392b")
        axes[1].set_xlabel("Mean |SHAP| (log-odds)")
        fig.tight_layout()
        fig.savefig(out / "res_shap.pdf")
        plt.close(fig)
        sv = preds / "shap_values_2024.npy"
        if sv.exists():
            shap_v = np.load(sv)
            rows = np.load(preds / "shap_rows_2024.npy")
            feats = store.features
            names = [k for k, _ in top[:4]]
            fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.8))
            X = store.rows(2024, rows, names)
            for ax, j, nm in zip(axes, range(4), names, strict=True):
                k = feats.index(nm)
                ax.scatter(X[:, j], shap_v[:, k], s=1, alpha=0.3, color="#2a7ab9", rasterized=True)
                if X[:, j].max() > 50 * max(np.median(X[:, j]), 1e-9):
                    ax.set_xscale("symlog")
                ax.set_xlabel(nm, fontsize=6)
                ax.axhline(0, color="k", lw=0.5)
            axes[0].set_ylabel("SHAP value")
            fig.tight_layout()
            fig.savefig(out / "res_shap_dependence.pdf")
            plt.close(fig)

    # risk map for one busy test window
    if "LightGBM" in cal:
        p = cal["LightGBM"]
        C = store.n_cells
        n = store.counts(2024)
        per_window = n.reshape(-1, C).sum(axis=1)
        w = int(np.argmax(per_window))
        first = pd.Timestamp(store.meta["first_window"])
        t_global = store.meta["year_start"]["2024"] + w
        when = first + pd.Timedelta(hours=3 * t_global)
        risk = p.reshape(-1, C)[w]
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
        cell_map(
            axes[0],
            store.cells,
            risk * 100,
            cmap="YlOrRd",
            vmax=np.quantile(risk * 100, 0.995),
            label="Predicted risk (%)",
        )
        hit = np.flatnonzero(n.reshape(-1, C)[w] > 0)
        import h3

        ll = np.array([h3.cell_to_latlng(store.cells[i]) for i in hit])
        if len(ll):
            axes[0].scatter(
                ll[:, 1],
                ll[:, 0],
                s=6,
                facecolors="none",
                edgecolors="k",
                lw=0.6,
                label="Observed collision",
            )
            axes[0].legend(frameon=False, loc="lower left")
        axes[0].set_title(f"{when:%a %d %b %Y, %H:%M}-{(when + pd.Timedelta(hours=3)):%H:%M}")
        mean_risk = p.reshape(-1, C).mean(axis=0)
        obs = (n.reshape(-1, C) > 0).mean(axis=0)
        cell_map(
            axes[1],
            store.cells,
            mean_risk * 100,
            cmap="YlOrRd",
            vmax=np.quantile(mean_risk * 100, 0.99),
            label="Mean predicted risk 2024 (%)",
        )
        axes[1].set_title(
            f"Correlation with observed rate: {np.corrcoef(mean_risk, obs)[0, 1]:.2f}"
        )
        fig.savefig(out / "res_risk_map.pdf")
        plt.close(fig)
        (out.parent / "metrics" / "risk_map.json").write_text(
            json.dumps(
                {
                    "window": str(when),
                    "collisions_in_window": int(per_window[w]),
                    "cells_with_collision": int(len(hit)),
                    "corr_mean_risk_vs_observed_rate": float(np.corrcoef(mean_risk, obs)[0, 1]),
                    "top5pct_cells_share_of_2024_positive_windows": float(
                        np.sort(obs)[::-1][: C // 20].sum() / obs.sum()
                    ),
                },
                indent=2,
            )
        )

    # ablation chart
    e3 = load(res / "metrics" / "e3_feature_groups.json")
    if e3:
        base = e3["main"]["2024"]["pr_auc"]
        keys = [k for k in e3 if k != "main"]
        vals = [e3[k]["2024"]["pr_auc"] - base for k in keys]
        fig, ax = plt.subplots(figsize=(3.3, 1.9))
        ax.barh(
            [k.replace("_", " ") for k in keys][::-1],
            vals[::-1],
            color=["#c0392b" if v < 0 else "#2a7ab9" for v in vals[::-1]],
        )
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("Change in test PR-AUC vs full model")
        fig.savefig(out / "res_ablation.pdf")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--interim", default=str(ROOT / "data" / "interim"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--preds", default=str(ROOT / "data" / "predictions"))
    args = ap.parse_args()
    store = FeatureStore(args.store)
    res = Path(args.results)
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    stats = eda(store, Path(args.interim), out)
    (res / "metrics" / "eda.json").write_text(json.dumps(stats, indent=2, default=float))
    results_figures(store, res, Path(args.preds), out)
    print(json.dumps({k: v for k, v in stats.items() if "distribution" not in k}, default=float))


if __name__ == "__main__":
    main()
