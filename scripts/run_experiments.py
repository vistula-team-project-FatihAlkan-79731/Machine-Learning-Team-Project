"""Train all models and run the experiments of the paper (E1-E8).

Stages (each stage caches its outputs, so the script can be resumed):

  hpo        Optuna search for LightGBM and XGBoost, small grids for the other baselines
  models     final models B0-B4 and LightGBM; predictions on 2023-2025
  evaluate   calibration, thresholds, metrics, bootstrap confidence intervals (E1, E7)
  ablation   E2 leakage, E3 feature groups, E4 imbalance, E5 validation, E6 weather
  shap       TreeSHAP explanations (E8)

Usage: ``python scripts/run_experiments.py --stages hpo models evaluate ablation shap``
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

from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from uarps.evaluation.metrics import (  # noqa: E402
    evaluate,
    fast_block_bootstrap,
    recall_at_k,
    threshold_for_budget,
    threshold_max_f1,
)
from uarps.features.build import FeatureStore  # noqa: E402
from uarps.models import train as T  # noqa: E402
from uarps.models.calibration import RiskCalibrator  # noqa: E402

T0 = time.time()
TRAIN_YEARS = [2018, 2019, 2020, 2021, 2022]
VAL_YEAR, TEST_YEAR, EXTRA_YEAR = 2023, 2024, 2025
BETA = 0.05  # share of negatives kept for training
BETA_HPO = 0.02  # smaller sample for hyperparameter search
BETA_VAL = 0.2  # validation subsample for early stopping and search
ABL_ROUNDS = 400  # tree cap for the E2-E6 variant models (time budget)
BETA_ABL = 0.02  # negative share for the E2-E6 variant models (time budget)
MODELS = [
    "B0_historical_rate",
    "B1_logistic_regression",
    "B2_random_forest",
    "B3_mlp",
    "B4_xgboost",
    "LightGBM",
]


def log(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


class Paths:
    def __init__(self, store: Path, results: Path, preds: Path):
        self.store, self.results, self.preds = store, results, preds
        for p in [results, preds, results / "metrics", results / "figures", results / "tables"]:
            p.mkdir(parents=True, exist_ok=True)

    def json(self, name: str) -> Path:
        return self.results / "metrics" / f"{name}.json"

    def pred(self, model: str, year: int) -> Path:
        return self.preds / f"{model}_{year}.npy"


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float))


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------------------
# Hyperparameter optimisation
# ---------------------------------------------------------------------------
def stage_hpo(store: FeatureStore, P: Paths, n_lgb: int, n_xgb: int) -> None:
    import optuna

    feats = store.features
    if load_json(P.json("hpo_lightgbm")) is None or load_json(P.json("hpo_xgboost")) is None:
        log("loading HPO samples")
        tr = T.load_sample(store, TRAIN_YEARS, BETA_HPO, feats)
        va = T.load_sample(store, [VAL_YEAR], BETA_VAL, feats)
        log(f"HPO train {tr.X.shape}, valid {va.X.shape}")

    if load_json(P.json("hpo_lightgbm")) is None:

        def obj_lgb(trial: optuna.Trial) -> float:
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 500, log=True),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
                "bagging_freq": 1,
                "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
                "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
            }
            pw = trial.suggest_float("pos_weight", 1.0, 20.0, log=True)
            b = T.lgbm_fit(tr, va, params, pw, num_boost_round=2000)
            trial.set_user_attr("best_iteration", int(b.best_iteration))
            return float(average_precision_score(va.y, T.lgbm_predict(b, va.X)))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(),
        )
        study.optimize(
            obj_lgb,
            n_trials=n_lgb,
            callbacks=[lambda s, t: log(f"LGB trial {t.number}: {t.value:.4f}")],
        )
        save_json(
            P.json("hpo_lightgbm"),
            {
                "best_value": study.best_value,
                "best_params": study.best_params,
                "best_iteration": study.best_trial.user_attrs["best_iteration"],
                "n_trials": len(study.trials),
                "trials": [
                    {"number": t.number, "value": t.value, "params": t.params} for t in study.trials
                ],
            },
        )

    if load_json(P.json("hpo_xgboost")) is None:

        def obj_xgb(trial: optuna.Trial) -> float:
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "eta": trial.suggest_float("eta", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
                "lambda": trial.suggest_float("lambda", 1e-8, 10.0, log=True),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 20.0, log=True),
            }
            m = T.xgb_fit(tr, va, params, rounds=1500)
            return float(average_precision_score(va.y, T.xgb_predict(m, va.X, feats)))

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
        )
        study.optimize(
            obj_xgb,
            n_trials=n_xgb,
            callbacks=[lambda s, t: log(f"XGB trial {t.number}: {t.value:.4f}")],
        )
        save_json(
            P.json("hpo_xgboost"),
            {
                "best_value": study.best_value,
                "best_params": study.best_params,
                "n_trials": len(study.trials),
            },
        )


# ---------------------------------------------------------------------------
# Final models and predictions
# ---------------------------------------------------------------------------
def stage_models(store: FeatureStore, P: Paths, only: list[str] | None) -> None:
    feats = store.features
    eval_years = [VAL_YEAR, TEST_YEAR] + (
        [EXTRA_YEAR] if str(EXTRA_YEAR) in store.meta["rows"] else []
    )
    todo = [
        m
        for m in MODELS
        if (only is None or m in only) and not all(P.pred(m, y).exists() for y in eval_years)
    ]
    if not todo:
        return
    info = load_json(P.json("models")) or {}
    log("loading training sample")
    tr = T.load_sample(store, TRAIN_YEARS, BETA, feats)
    va = T.load_sample(store, [VAL_YEAR], BETA_VAL, feats)
    log(f"train {tr.X.shape} positives {int(tr.y.sum())}; valid {va.X.shape}")

    for m in todo:
        t = time.time()
        log(f"fitting {m}")
        pw = 1.0
        if m == "B0_historical_rate":
            f = T.historical_rate(store, TRAIN_YEARS)
            for y in eval_years:
                np.save(P.pred(m, y), f(y))
            info[m] = {"beta_effective": 1.0}
        elif m == "B1_logistic_regression":
            from sklearn.linear_model import LogisticRegression

            sc = T.Standardiser().fit(T.log1p_heavy(tr.X, feats))
            Xt = sc.transform(T.log1p_heavy(tr.X, feats))
            Xv = sc.transform(T.log1p_heavy(va.X, feats))
            best = None
            for c in [0.01, 0.1, 1.0]:
                lr = LogisticRegression(C=c, max_iter=500)
                lr.fit(Xt, tr.y)
                ap = average_precision_score(va.y, lr.predict_proba(Xv)[:, 1])
                log(f"  C={c}: valid AP {ap:.4f}")
                if best is None or ap > best[0]:
                    best = (ap, c, lr)
            lr = best[2]

            def pred(X, lr=lr, sc=sc):
                return lr.predict_proba(sc.transform(T.log1p_heavy(X, feats)))[:, 1]

            for y in eval_years:
                np.save(P.pred(m, y), T.predict_year(pred, store, y, feats))
            info[m] = {"C": best[1], "valid_ap_subsample": best[0], "beta_effective": BETA}
        elif m == "B2_random_forest":
            from sklearn.ensemble import RandomForestClassifier

            best = None
            for leaf in [50, 200]:
                rf = RandomForestClassifier(
                    n_estimators=200,
                    max_depth=18,
                    min_samples_leaf=leaf,
                    max_features="sqrt",
                    max_samples=0.3,
                    n_jobs=2,
                    random_state=42,
                )
                rf.fit(np.nan_to_num(tr.X), tr.y)
                ap = average_precision_score(va.y, rf.predict_proba(np.nan_to_num(va.X))[:, 1])
                log(f"  min_samples_leaf={leaf}: valid AP {ap:.4f}")
                if best is None or ap > best[0]:
                    best = (ap, leaf, rf)
            rf = best[2]

            def pred(X, rf=rf):
                return rf.predict_proba(np.nan_to_num(X))[:, 1]

            for y in eval_years:
                np.save(P.pred(m, y), T.predict_year(pred, store, y, feats, chunk=300_000))
            info[m] = {
                "min_samples_leaf": best[1],
                "n_estimators": 200,
                "max_depth": 18,
                "valid_ap_subsample": best[0],
                "beta_effective": BETA,
            }
        elif m == "B3_mlp":
            best = None
            for hidden, lr_ in [((128, 64), 1e-3), ((256, 128, 64), 5e-4)]:
                for pw_ in [1.0, 5.0]:
                    net = T.TorchMLP(hidden=hidden, lr=lr_, pos_weight=pw_, epochs=8).fit(tr, va)
                    log(f"  hidden={hidden} lr={lr_} pos_weight={pw_}: valid AP {net.best_ap:.4f}")
                    if best is None or net.best_ap > best[0]:
                        best = (net.best_ap, {"hidden": hidden, "lr": lr_, "pos_weight": pw_}, net)
            net = best[2]
            pw = best[1]["pos_weight"]
            for y in eval_years:
                np.save(P.pred(m, y), T.predict_year(net.predict, store, y, feats))
            info[m] = {
                **best[1],
                "valid_ap_subsample": best[0],
                "history": net.history,
                "beta_effective": BETA / pw,
            }
        elif m == "B4_xgboost":
            hp = load_json(P.json("hpo_xgboost"))["best_params"]
            model = T.xgb_fit(tr, va, hp)
            pw = hp["scale_pos_weight"]

            def pred(X, model=model):
                return T.xgb_predict(model, X, feats)

            for y in eval_years:
                np.save(P.pred(m, y), T.predict_year(pred, store, y, feats))
            info[m] = {
                "params": hp,
                "best_iteration": int(model.best_iteration),
                "beta_effective": BETA / pw,
            }
        elif m == "LightGBM":
            hp = dict(load_json(P.json("hpo_lightgbm"))["best_params"])
            pw = hp.pop("pos_weight")
            b = T.lgbm_fit(tr, va, {**hp, "bagging_freq": 1}, pw, num_boost_round=4000)
            b.save_model(str(P.preds / "lightgbm_model.txt"))
            for y in eval_years:
                np.save(
                    P.pred(m, y),
                    T.predict_year(lambda X, b=b: T.lgbm_predict(b, X), store, y, feats),
                )
            info[m] = {
                "params": hp,
                "pos_weight": pw,
                "best_iteration": int(b.best_iteration),
                "beta_effective": BETA / pw,
            }
        info[m]["fit_and_predict_minutes"] = (time.time() - t) / 60
        save_json(P.json("models"), info)
        log(f"{m} done in {(time.time() - t) / 60:.1f} min")


# ---------------------------------------------------------------------------
# Evaluation: calibration, thresholds, metrics, confidence intervals (E1, E7)
# ---------------------------------------------------------------------------
def day_groups(store: FeatureStore, year: int) -> np.ndarray:
    return np.arange(store.n_rows(year)) // (store.n_cells * 8)


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    """Reliability curve on quantile bins of the predicted probability, and ECE."""
    q = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, len(q) - 2)
    mean_p = np.bincount(idx, weights=p, minlength=len(q) - 1)
    mean_y = np.bincount(idx, weights=y, minlength=len(q) - 1)
    n = np.bincount(idx, minlength=len(q) - 1)
    ok = n > 0
    mp, my, nn = mean_p[ok] / n[ok], mean_y[ok] / n[ok], n[ok]
    ece = float(np.sum(nn * np.abs(mp - my)) / nn.sum())
    return {"mean_pred": mp.tolist(), "obs_rate": my.tolist(), "n": nn.tolist(), "ece": ece}


def stage_evaluate(store: FeatureStore, P: Paths, n_boot: int) -> None:
    info = load_json(P.json("models"))
    yv = store.y(VAL_YEAR)
    years = [TEST_YEAR] + ([EXTRA_YEAR] if P.pred("LightGBM", EXTRA_YEAR).exists() else [])
    results, calib, cal_preds = {}, {}, {}
    for m in MODELS:
        if not P.pred(m, VAL_YEAR).exists():
            continue
        be = info[m]["beta_effective"]
        cal = RiskCalibrator(beta=be).fit(np.load(P.pred(m, VAL_YEAR)), yv)
        pv = cal.transform(np.load(P.pred(m, VAL_YEAR)))
        thr_f1 = threshold_max_f1(yv, pv)
        results[m] = {}
        for yr in years:
            raw = np.load(P.pred(m, yr))
            yt = store.y(yr)
            pc = cal.transform(raw)
            cal_preds[(m, yr)] = pc
            r = evaluate(yt, pc, threshold=thr_f1)
            thr5 = threshold_for_budget(pc, 5)
            r5 = evaluate(yt, pc, threshold=thr5)
            r["budget5"] = {k: r5[k] for k in ["precision", "recall", "f1", "tp", "fp", "fn"]}
            r["threshold_f1_val"] = thr_f1
            results[m][str(yr)] = r
            if yr == TEST_YEAR:
                from uarps.models.calibration import prior_correction

                calib[m] = {
                    "uncalibrated": {
                        "brier": float(np.mean((raw - yt) ** 2)),
                        **reliability(yt, raw),
                    },
                    "prior_corrected": {
                        "brier": float(np.mean((prior_correction(raw, be) - yt) ** 2)),
                        **reliability(yt, prior_correction(raw, be)),
                    },
                    "isotonic": {"brier": float(np.mean((pc - yt) ** 2)), **reliability(yt, pc)},
                }
            log(
                f"{m} {yr}: PR-AUC {r['pr_auc']:.4f} ROC-AUC {r['roc_auc']:.4f} "
                f"R@5 {r['recall_at_5pct']:.3f} Brier {r['brier']:.6f}"
            )
    save_json(P.json("e1_model_comparison"), results)
    save_json(P.json("e7_calibration"), calib)

    # paired moving-block bootstrap over days on the test year (same resamples for all models)
    yt = store.y(TEST_YEAR)
    g = day_groups(store, TEST_YEAR)
    scores = {m: cal_preds[(m, TEST_YEAR)] for m in MODELS if (m, TEST_YEAR) in cal_preds}
    boot = fast_block_bootstrap(yt, scores, g, n_resamples=n_boot, block_len=7)

    def ci(x):
        lo, hi = np.nanquantile(x, [0.025, 0.975])
        return [float(np.nanmean(x)), float(lo), float(hi)]

    ci_out = {}
    lg = boot["LightGBM"]
    for m in scores:
        if m == "LightGBM":
            continue
        d = lg - boot[m]
        ci_out[m] = {
            "delta_pr_auc": ci(d[:, 0]),
            "delta_recall_at_5pct": ci(d[:, 1]),
            "p_lightgbm_not_better_pr_auc": float(np.mean(d[:, 0] <= 0)),
        }
        log(f"LightGBM - {m}: dPR-AUC {ci_out[m]['delta_pr_auc']}")
    ci_out["absolute"] = {
        m: {"pr_auc": ci(boot[m][:, 0]), "recall_at_5pct": ci(boot[m][:, 1])} for m in scores
    }
    ci = ci_out
    save_json(P.json("e1_bootstrap_ci"), {"n_resamples": n_boot, "block_days": 7, **ci})
    np.save(P.preds / "LightGBM_2024_calibrated.npy", cal_preds[("LightGBM", TEST_YEAR)])


# ---------------------------------------------------------------------------
# Ablations and validation experiments (E2-E6)
# ---------------------------------------------------------------------------
def fixed_lgbm(store: FeatureStore, P: Paths):
    hp = dict(load_json(P.json("hpo_lightgbm"))["best_params"])
    pw = hp.pop("pos_weight")
    return {**hp, "bagging_freq": 1}, pw


def quick_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    ok = ~np.isnan(p)
    return {
        "pr_auc": float(average_precision_score(y[ok], p[ok])),
        "roc_auc": float(roc_auc_score(y[ok], p[ok])),
        "recall_at_5pct": recall_at_k(y[ok], p[ok], 5),
        "positive_rate": float(y[ok].mean()),
        "n": int(ok.sum()),
    }


def run_variant(
    store,
    P,
    name,
    features,
    train_years=None,
    test_years=(TEST_YEAR,),
    objective=None,
    pos_weight=None,
    extra_train=None,
    extra_eval=None,
    cell_mask_train=None,
    cell_mask_test=None,
):
    path = P.json(f"variant_{name}")
    if path.exists():
        return load_json(path)
    t = time.time()
    params, pw = fixed_lgbm(store, P)
    pw = pw if pos_weight is None else pos_weight
    train_years = train_years or TRAIN_YEARS
    tr = T.load_sample(store, train_years, BETA_ABL, features, cell_mask=cell_mask_train)
    va_year = max(train_years) + 1
    va = T.load_sample(store, [va_year], BETA_VAL, features, cell_mask=cell_mask_train)
    if extra_train is not None:
        tr, va = extra_train(tr), extra_train(va)
    b = T.lgbm_fit(tr, va, params, pw, num_boost_round=ABL_ROUNDS, objective=objective)
    out = {
        "features": len(tr.features),
        "train_years": train_years,
        "best_iteration": int(b.best_iteration),
    }
    for yr in test_years:
        if extra_eval is not None:
            p, y = extra_eval(b, yr)
        else:
            p = T.predict_year(
                lambda X, b=b: T.lgbm_predict(b, X),
                store,
                yr,
                tr.features,
                cell_mask=cell_mask_test,
            )
            y = store.y(yr)
        out[str(yr)] = quick_metrics(y, p)
    out["minutes"] = (time.time() - t) / 60
    save_json(path, out)
    log(f"variant {name}: {json.dumps({k: out[k] for k in out if k.isdigit()})}")
    return out


def stage_ablation(store: FeatureStore, P: Paths, interim: Path) -> None:
    feats = store.features
    res = {"main": run_variant(store, P, "main", feats)}

    # E3: leave-one-group-out
    for g in T.GROUPS:
        res[f"without_{g}"] = run_variant(store, P, f"without_{g}", T.features_without(store, [g]))
    res["history_only"] = run_variant(
        store, P, "history_only", [f for f in feats if f.startswith("hist_")]
    )
    save_json(P.json("e3_feature_groups"), res)

    # E4: imbalance strategies
    e4 = {
        "no_weighting": run_variant(store, P, "no_weighting", feats, pos_weight=1.0),
        "class_weighting": res["main"],
        "focal_loss": run_variant(
            store, P, "focal_loss", feats, pos_weight=1.0, objective=T.focal_objective(2.0, 0.25)
        ),
    }
    save_json(P.json("e4_imbalance"), e4)

    # E6: weather information available at prediction time
    current = [
        "weather_precipitation",
        "weather_snowfall",
        "weather_temperature",
        "weather_wind_max",
        "weather_cloud_cover",
    ]
    e6 = {
        "observed_window_weather": res["main"],
        "lagged_weather_only": run_variant(
            store, P, "lagged_weather_only", [f for f in feats if f not in current]
        ),
        "no_weather": res["without_weather"],
    }
    save_json(P.json("e6_weather"), e6)

    # E5: validation strategies
    e5 = {"chronological_2024": res["main"]}
    e5["backtest_2021"] = run_variant(
        store, P, "backtest_2021", feats, train_years=[2018, 2019], test_years=(2021,)
    )
    e5["backtest_2022"] = run_variant(
        store, P, "backtest_2022", feats, train_years=[2018, 2019, 2020], test_years=(2022,)
    )
    e5["without_covid_years"] = run_variant(
        store, P, "without_covid_years", feats, train_years=[2018, 2019, 2022]
    )
    e5["random_split"] = random_split_experiment(store, P, feats)
    e5["spatial_blocks"] = spatial_block_experiment(store, P, feats, interim)
    save_json(P.json("e5_validation"), e5)

    # E2: post-event police attributes as inputs
    save_json(
        P.json("e2_leakage"),
        {
            "main": res["main"],
            "with_police_scene_attributes": leakage_experiment(store, P, feats, interim),
        },
    )


def random_split_experiment(store, P, feats):
    """Train/test on a random 80/20 split of the subsampled 2018-2024 rows, compared with the
    chronological model evaluated on the same subsampled design."""
    path = P.json("variant_random_split")
    if path.exists():
        return load_json(path)
    params, pw = fixed_lgbm(store, P)
    years = TRAIN_YEARS + [VAL_YEAR, TEST_YEAR]
    s = T.load_sample(store, years, BETA_ABL, feats)
    rng = np.random.default_rng(7)
    test = rng.random(len(s.y)) < 0.2
    fit_idx = np.flatnonzero(~test)
    val_mask = rng.random(len(fit_idx)) < 0.1
    tr = T.Sample(s.X[fit_idx[~val_mask]], s.y[fit_idx[~val_mask]], s.year, s.row, feats)
    va = T.Sample(s.X[fit_idx[val_mask]], s.y[fit_idx[val_mask]], s.year, s.row, feats)
    b = T.lgbm_fit(tr, va, params, pw, num_boost_round=ABL_ROUNDS)
    p_rand = T.lgbm_predict(b, s.X[test])
    # chronological model on the 2024 rows of the same subsampled design
    tr2 = T.load_sample(store, TRAIN_YEARS, BETA_ABL, feats)
    va2 = T.load_sample(store, [VAL_YEAR], BETA_VAL, feats)
    b2 = T.lgbm_fit(tr2, va2, params, pw, num_boost_round=ABL_ROUNDS)
    m24 = s.year == TEST_YEAR
    out = {
        "note": "both evaluated on subsampled rows (all positives, 2% of negatives)",
        "random_split_test": quick_metrics(s.y[test], p_rand),
        "chronological_test_2024_subsampled": quick_metrics(s.y[m24], T.lgbm_predict(b2, s.X[m24])),
    }
    save_json(path, out)
    log(f"random split: {json.dumps(out)}")
    return out


def spatial_block_experiment(store, P, feats, interim, folds: int = 3):
    """Hold out whole H3 resolution-6 parent blocks: train without them, predict them in 2024."""
    path = P.json("variant_spatial_blocks")
    if path.exists():
        return load_json(path)
    cells = pd.read_parquet(interim / "cells.parquet").set_index("cell").reindex(store.cells)
    parents = cells["parent6"].to_numpy()
    uniq = np.unique(parents)
    rng = np.random.default_rng(11)
    fold_of_parent = dict(zip(uniq, rng.permutation(len(uniq)) % folds, strict=True))
    fold = np.array([fold_of_parent[p] for p in parents])
    params, pw = fixed_lgbm(store, P)
    pred = np.full(store.n_rows(TEST_YEAR), np.nan, dtype=np.float32)
    for k in range(folds):
        tr = T.load_sample(store, TRAIN_YEARS, BETA_ABL, feats, cell_mask=fold != k)
        va = T.load_sample(store, [VAL_YEAR], BETA_VAL, feats, cell_mask=fold != k)
        b = T.lgbm_fit(tr, va, params, pw, num_boost_round=ABL_ROUNDS)
        p = T.predict_year(
            lambda X, b=b: T.lgbm_predict(b, X), store, TEST_YEAR, feats, cell_mask=fold == k
        )
        ok = ~np.isnan(p)
        pred[ok] = p[ok]
        log(f"spatial fold {k} done")
    out = {
        "folds": folds,
        "parent_resolution": 6,
        "n_blocks": int(len(uniq)),
        "spatial_holdout_2024": quick_metrics(store.y(TEST_YEAR), pred),
    }
    save_json(path, out)
    return out


def leakage_experiment(store, P, feats, interim):
    """E2: add police-recorded scene attributes (known only after a collision)."""
    path = P.json("variant_with_police_scene_attributes")
    if path.exists():
        return load_json(path)
    col = pd.read_parquet(interim / "collisions.parquet")
    col = col[col["in_study_area"]].sort_values("timestamp")
    pos = {c: i for i, c in enumerate(store.cells)}
    first = np.datetime64(store.meta["first_window"])
    t = ((col["timestamp"].to_numpy() - first) / np.timedelta64(3, "h")).astype(int)
    c = col["cell"].map(pos).to_numpy()
    attrs = ["light_conditions", "road_surface_conditions", "weather_conditions"]
    table = {}
    for a in attrs:
        v = pd.to_numeric(col[a], errors="coerce").fillna(-1).to_numpy()
        table[a] = dict(zip(zip(c, t, strict=True), v, strict=True))

    def scene(year, rows):
        tt = store.meta["year_start"][str(year)] + rows // store.n_cells
        cc = rows % store.n_cells
        return np.stack(
            [[table[a].get((ci, ti), -1.0) for ci, ti in zip(cc, tt, strict=True)] for a in attrs],
            axis=1,
        ).astype(np.float32)

    params, pw = fixed_lgbm(store, P)

    def augment(s):
        extra = np.concatenate([scene(int(yr), s.row[s.year == yr]) for yr in np.unique(s.year)])
        return T.Sample(np.hstack([s.X, extra]), s.y, s.year, s.row, s.features + attrs)

    tr0 = T.load_sample(store, TRAIN_YEARS, BETA_ABL, feats)
    va0 = T.load_sample(store, [VAL_YEAR], BETA_VAL, feats)
    te0 = T.load_sample(store, [TEST_YEAR], BETA_ABL, feats)
    b0 = T.lgbm_fit(tr0, va0, params, pw, num_boost_round=ABL_ROUNDS)
    tr, va, te = augment(tr0), augment(va0), augment(te0)
    b = T.lgbm_fit(tr, va, params, pw, num_boost_round=ABL_ROUNDS)
    base = te0
    out = {
        "note": "evaluated on subsampled 2024 rows (all positives, 2% of negatives)",
        "with_scene_attributes": quick_metrics(te.y, T.lgbm_predict(b, te.X)),
        "without_scene_attributes": quick_metrics(base.y, T.lgbm_predict(b0, base.X)),
    }
    save_json(path, out)
    log(f"leakage: {json.dumps(out)}")
    return out


# ---------------------------------------------------------------------------
# SHAP (E8)
# ---------------------------------------------------------------------------
def stage_shap(store: FeatureStore, P: Paths) -> None:
    import lightgbm as lgb
    import shap

    if P.json("e8_shap").exists():
        return
    b = lgb.Booster(model_file=str(P.preds / "lightgbm_model.txt"))
    feats = store.features
    y = store.y(TEST_YEAR)
    rng = np.random.default_rng(3)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    idx = np.sort(
        np.concatenate(
            [
                rng.choice(pos, min(5000, len(pos)), replace=False),
                rng.choice(neg, 15000, replace=False),
            ]
        )
    )
    X = store.rows(TEST_YEAR, idx, feats)
    sv = shap.TreeExplainer(b).shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    np.save(P.preds / "shap_values_2024.npy", sv.astype(np.float32))
    np.save(P.preds / "shap_rows_2024.npy", idx)
    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(-imp)
    groups = {}
    for f, v in zip(feats, imp, strict=True):
        groups[T.group_of(f)] = groups.get(T.group_of(f), 0.0) + float(v)
    save_json(
        P.json("e8_shap"),
        {
            "n_rows": int(len(idx)),
            "positives": int(y[idx].sum()),
            "mean_abs_shap": {feats[i]: float(imp[i]) for i in order},
            "group_mean_abs_shap": dict(sorted(groups.items(), key=lambda kv: -kv[1])),
        },
    )
    log("SHAP done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--interim", default=str(ROOT / "data" / "interim"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--preds", default=str(ROOT / "data" / "predictions"))
    ap.add_argument(
        "--stages", nargs="+", default=["hpo", "models", "evaluate", "ablation", "shap"]
    )
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n-lgb", type=int, default=40)
    ap.add_argument("--n-xgb", type=int, default=15)
    ap.add_argument("--n-boot", type=int, default=300)
    args = ap.parse_args()
    store = FeatureStore(args.store)
    P = Paths(Path(args.store), Path(args.results), Path(args.preds))
    log(f"store: {len(store.features)} features, {store.n_cells} cells")
    if "hpo" in args.stages:
        stage_hpo(store, P, args.n_lgb, args.n_xgb)
    if "models" in args.stages:
        stage_models(store, P, args.models)
    if "evaluate" in args.stages:
        stage_evaluate(store, P, args.n_boot)
    if "ablation" in args.stages:
        stage_ablation(store, P, Path(args.interim))
    if "shap" in args.stages:
        stage_shap(store, P)
    log("finished")


if __name__ == "__main__":
    main()
