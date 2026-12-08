"""Training utilities for the proposed model and the baselines.

All models are trained on a subsample (all positives, a share ``beta`` of negatives) of the
training years and predict probabilities on the full grid of later years.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from uarps.features.build import FeatureStore

GROUPS = ["hist", "traffic", "weather", "time", "road"]


def group_of(feature: str) -> str:
    return feature.split("_", 1)[0]


def features_without(
    store: FeatureStore, drop_groups: list[str] | None = None, drop: list[str] | None = None
) -> list[str]:
    drop_groups = drop_groups or []
    drop = drop or []
    return [f for f in store.features if group_of(f) not in drop_groups and f not in drop]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
@dataclass
class Sample:
    X: np.ndarray
    y: np.ndarray
    year: np.ndarray
    row: np.ndarray
    features: list[str] = field(default_factory=list)


def subsample_rows(
    store: FeatureStore, year: int, beta: float, seed: int, cell_mask: np.ndarray | None = None
) -> np.ndarray:
    """All positive rows and a random share ``beta`` of negative rows of one year."""
    y = store.y(year)
    rng = np.random.default_rng(seed + year)
    keep = (y == 1) | (rng.random(len(y)) < beta)
    if cell_mask is not None:
        keep &= cell_mask[np.arange(len(y)) % store.n_cells]
    return np.flatnonzero(keep)


def load_sample(
    store: FeatureStore,
    years: list[int],
    beta: float,
    features: list[str],
    seed: int = 42,
    cell_mask: np.ndarray | None = None,
) -> Sample:
    Xs, ys, yrs, rows = [], [], [], []
    for yr in years:
        idx = subsample_rows(store, yr, beta, seed, cell_mask)
        Xs.append(store.rows(yr, idx, features))
        ys.append(store.y(yr)[idx])
        yrs.append(np.full(len(idx), yr, dtype=np.int16))
        rows.append(idx)
    return Sample(
        np.concatenate(Xs),
        np.concatenate(ys).astype(np.float32),
        np.concatenate(yrs),
        np.concatenate(rows),
        features,
    )


def predict_year(
    predict_fn,
    store: FeatureStore,
    year: int,
    features: list[str],
    chunk: int = 600_000,
    cell_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Predict every row of a year in chunks; rows outside ``cell_mask`` get NaN."""
    n = store.n_rows(year)
    out = np.empty(n, dtype=np.float32)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        out[a:b] = predict_fn(store.block(year, a, b, features))
    if cell_mask is not None:
        out[~cell_mask[np.arange(n) % store.n_cells]] = np.nan
    return out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def lgbm_fit(
    train: Sample,
    valid: Sample | None,
    params: dict,
    pos_weight: float,
    num_boost_round: int = 3000,
    objective=None,
    verbose: bool = False,
):
    import lightgbm as lgb

    w = np.where(train.y == 1, pos_weight, 1.0).astype(np.float32)
    p = {
        "objective": "binary",
        "verbosity": -1,
        "num_threads": 2,
        "seed": 42,
        "feature_pre_filter": False,
        **params,
    }
    init = None
    if objective is not None:
        p["objective"] = objective
        base = float(np.average(train.y, weights=w))
        init = np.full(len(train.y), np.log(base / (1 - base)))
    dtrain = lgb.Dataset(
        train.X,
        train.y,
        weight=w,
        init_score=init,
        feature_name=train.features,
        free_raw_data=False,
    )
    callbacks = [lgb.log_evaluation(200 if verbose else 0)]
    valid_sets = []
    if valid is not None:
        vinit = None if objective is None else np.full(len(valid.y), init[0])
        dvalid = lgb.Dataset(valid.X, valid.y, init_score=vinit, reference=dtrain)
        valid_sets = [dvalid]
        callbacks.append(lgb.early_stopping(100, verbose=False))
        if objective is not None:
            p["metric"] = "None"

            def ap_metric(preds, ds):
                from sklearn.metrics import average_precision_score

                return "ap", average_precision_score(ds.get_label(), preds), True

            return _train_lgb(
                p,
                dtrain,
                num_boost_round,
                valid_sets,
                callbacks,
                ap_metric,
                init_offset=float(init[0]),
            )
        p.setdefault("metric", "average_precision")
    return _train_lgb(p, dtrain, num_boost_round, valid_sets, callbacks, None, None)


def _train_lgb(params, dtrain, rounds, valid_sets, callbacks, feval, init_offset):
    import lightgbm as lgb

    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=rounds,
        valid_sets=valid_sets,
        feval=feval,
        callbacks=callbacks,
    )
    booster.init_offset = init_offset
    return booster


def lgbm_predict(booster, X: np.ndarray) -> np.ndarray:
    it = booster.best_iteration or None
    if getattr(booster, "init_offset", None) is not None:
        raw = booster.predict(X, num_iteration=it, raw_score=True) + booster.init_offset
        return (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)
    return booster.predict(X, num_iteration=it).astype(np.float32)


def focal_objective(gamma: float = 2.0, alpha: float = 0.25):
    """LightGBM custom objective for the focal loss (Eq. 11); Hessian by finite differences."""

    def grad(z, y):
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        g1 = alpha * (1 - p) ** gamma * (gamma * p * np.log(p) - (1 - p))
        g0 = (1 - alpha) * p**gamma * (p - gamma * (1 - p) * np.log(1 - p))
        return np.where(y == 1, g1, g0)

    def obj(preds, ds):
        y = ds.get_label()
        w = ds.get_weight()
        eps = 1e-3
        g = grad(preds, y)
        h = (grad(preds + eps, y) - grad(preds - eps, y)) / (2 * eps)
        h = np.maximum(h, 1e-6)
        if w is not None:
            g, h = g * w, h * w
        return g, h

    return obj


def xgb_fit(train: Sample, valid: Sample, params: dict, rounds: int = 3000):
    import xgboost as xgb

    dtrain = xgb.DMatrix(train.X, label=train.y, feature_names=train.features)
    dvalid = xgb.DMatrix(valid.X, label=valid.y, feature_names=train.features)
    p = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "nthread": 2,
        "seed": 42,
        **params,
    }
    return xgb.train(
        p, dtrain, rounds, evals=[(dvalid, "valid")], early_stopping_rounds=100, verbose_eval=False
    )


def xgb_predict(model, X: np.ndarray, features: list[str]) -> np.ndarray:
    import xgboost as xgb

    d = xgb.DMatrix(X, feature_names=features)
    return model.predict(d, iteration_range=(0, model.best_iteration + 1)).astype(np.float32)


class Standardiser:
    """Z-score standardisation (Eq. 3) with median imputation, fitted on training data."""

    def fit(self, X: np.ndarray) -> Standardiser:
        self.med = np.nanmedian(X, axis=0)
        Xf = np.where(np.isnan(X), self.med, X)
        self.mu = Xf.mean(axis=0)
        self.sd = Xf.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xf = np.where(np.isnan(X), self.med, X)
        return ((Xf - self.mu) / self.sd).astype(np.float32)


def log1p_heavy(X: np.ndarray, features: list[str]) -> np.ndarray:
    """log1p of count and volume features, used for the linear and neural baselines."""
    X = X.copy()
    for j, f in enumerate(features):
        if f.startswith(
            (
                "hist_",
                "traffic_daily",
                "traffic_exposure",
                "traffic_lag1",
                "traffic_cycles",
                "road_",
                "weather_precip",
                "weather_snow",
            )
        ):
            X[:, j] = np.log1p(np.maximum(X[:, j], 0))
    return X


class TorchMLP:
    """Baseline B3: multilayer perceptron (Eq. 9) trained with Adam (Eq. 15)."""

    def __init__(
        self,
        hidden=(128, 64),
        dropout=0.2,
        lr=1e-3,
        weight_decay=1e-5,
        pos_weight=1.0,
        epochs=8,
        batch=2048,
        seed=42,
    ):
        self.hidden, self.dropout, self.lr = hidden, dropout, lr
        self.weight_decay, self.pos_weight = weight_decay, pos_weight
        self.epochs, self.batch, self.seed = epochs, batch, seed

    def fit(self, train: Sample, valid: Sample):
        import torch
        from sklearn.metrics import average_precision_score

        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        self.features = train.features
        self.scaler = Standardiser().fit(log1p_heavy(train.X, self.features))
        Xt = torch.from_numpy(self.scaler.transform(log1p_heavy(train.X, self.features)))
        yt = torch.from_numpy(train.y)
        layers, d = [], Xt.shape[1]
        for h in self.hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(self.dropout)]
            d = h
        layers.append(torch.nn.Linear(d, 1))
        self.net = torch.nn.Sequential(*layers)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pos_weight))
        best, best_state, self.history = -1.0, None, []
        g = torch.Generator().manual_seed(self.seed)
        for _epoch in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(yt), generator=g)
            for a in range(0, len(yt), self.batch):
                i = perm[a : a + self.batch]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[i]).squeeze(1), yt[i])
                loss.backward()
                opt.step()
            ap = average_precision_score(valid.y, self.predict(valid.X))
            self.history.append(float(ap))
            if ap > best:
                best = ap
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(best_state)
        self.best_ap = best
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.net.eval()
        with torch.no_grad():
            Z = torch.from_numpy(self.scaler.transform(log1p_heavy(X, self.features)))
            out = torch.sigmoid(self.net(Z).squeeze(1)).numpy()
        return out.astype(np.float32)


def historical_rate(store: FeatureStore, train_years: list[int], smoothing: float = 50.0):
    """Baseline B0: smoothed positive rate per (cell, window of week) over the training years.

    Returns a function mapping (year, row indices) to probabilities.
    """
    C = store.n_cells
    W = 56
    pos = np.zeros((C, W))
    cnt = np.zeros((C, W))
    first = np.datetime64(store.meta["first_window"])
    for yr in train_years:
        y = store.y(yr).astype(float)
        t = store.meta["year_start"][str(yr)] + np.arange(len(y) // C)
        times = first + (t * 3).astype("timedelta64[h]")
        dow = (times.astype("datetime64[D]").view("int64") - 4) % 7  # 1970-01-01 = Thursday
        wod = (times.astype("datetime64[h]").view("int64") % 24) // 3
        slot = np.repeat(dow * 8 + wod, C)
        cell = np.tile(np.arange(C), len(t))
        np.add.at(pos, (cell, slot), y)
        np.add.at(cnt, (cell, slot), 1)
    g = pos.sum() / cnt.sum()
    cell_rate = (pos.sum(1) + smoothing * g) / (cnt.sum(1) + smoothing)
    rate = (pos + smoothing * cell_rate[:, None]) / (cnt + smoothing)

    def predict(year: int, rows: np.ndarray | None = None) -> np.ndarray:
        n = store.n_rows(year)
        rows = np.arange(n) if rows is None else rows
        t = store.meta["year_start"][str(year)] + rows // C
        times = first + (t * 3).astype("timedelta64[h]")
        dow = (times.astype("datetime64[D]").view("int64") - 4) % 7
        wod = (times.astype("datetime64[h]").view("int64") % 24) // 3
        return rate[rows % C, dow * 8 + wod].astype(np.float32)

    return predict
