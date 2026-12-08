"""Evaluation metrics for rare-event risk prediction (Section "Proposed Evaluation Strategy")."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_k(y_true: Sequence[int], y_score: Sequence[float], k_percent: float) -> float:
    """Share of all positives captured in the top ``k_percent`` % of ranked samples (Eq. 24)."""
    y = np.asarray(y_true)
    s = np.asarray(y_score)
    if not 0 < k_percent <= 100:
        raise ValueError("k_percent must be in (0, 100]")
    total = y.sum()
    if total == 0:
        return float("nan")
    n_top = max(1, int(np.ceil(len(s) * k_percent / 100.0)))
    top_idx = np.argsort(-s, kind="stable")[:n_top]
    return float(y[top_idx].sum() / total)


def threshold_max_f1(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Decision threshold that maximises F1 (to be chosen on the validation year only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    # the last precision/recall pair has no threshold
    return float(thresholds[int(np.argmax(f1[:-1]))])


def threshold_for_budget(y_score: Sequence[float], k_percent: float) -> float:
    """Score threshold that flags the top ``k_percent`` % of samples."""
    s = np.asarray(y_score)
    return float(np.quantile(s, 1.0 - k_percent / 100.0))


def evaluate(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float,
    k_percents: Sequence[float] = (1, 5, 10),
) -> dict[str, float]:
    """Compute all evaluation metrics of the paper for one set of predictions."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    y_pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    results = {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "brier": float(brier_score_loss(y, s)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "positive_rate": float(y.mean()),
    }
    for k in k_percents:
        results[f"recall_at_{k:g}pct"] = recall_at_k(y, s, k)
    return results


def _block_indices(groups: np.ndarray, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Sample row indices by a moving-block bootstrap over ordered groups (for example days)."""
    unique = np.unique(groups)
    n_groups = len(unique)
    block_len = max(1, min(block_len, n_groups))
    n_blocks = int(np.ceil(n_groups / block_len))
    starts = rng.integers(0, n_groups - block_len + 1, size=n_blocks)
    chosen = np.concatenate([unique[s : s + block_len] for s in starts])[:n_groups]
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    left = np.searchsorted(sorted_groups, chosen, side="left")
    right = np.searchsorted(sorted_groups, chosen, side="right")
    return np.concatenate([order[a:b] for a, b in zip(left, right, strict=True)])


def block_bootstrap_ci(
    y_true: Sequence[int],
    scores: Sequence[float] | tuple[Sequence[float], Sequence[float]],
    groups: Sequence,
    metric: Callable[[np.ndarray, np.ndarray], float] = average_precision_score,
    n_resamples: int = 1000,
    block_len: int = 7,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Moving-block bootstrap confidence interval for a metric or a paired difference.

    If ``scores`` is a tuple ``(scores_a, scores_b)``, the interval is computed for
    ``metric(y, scores_a) - metric(y, scores_b)`` on the same resampled rows.

    Returns ``(point_estimate, lower, upper)``.
    """
    y = np.asarray(y_true)
    g = np.asarray(groups)
    paired = isinstance(scores, tuple)
    if paired:
        a, b = (np.asarray(x, dtype=float) for x in scores)

        def stat(idx: np.ndarray) -> float:
            return metric(y[idx], a[idx]) - metric(y[idx], b[idx])
    else:
        s = np.asarray(scores, dtype=float)

        def stat(idx: np.ndarray) -> float:
            return metric(y[idx], s[idx])

    point = stat(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        idx = _block_indices(g, block_len, rng)
        if y[idx].min() == y[idx].max():  # resample without both classes
            continue
        values.append(stat(idx))
    lower, upper = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lower), float(upper)


# ---------------------------------------------------------------------------
# Fast block bootstrap for very large prediction sets
# ---------------------------------------------------------------------------
class SortedScores:
    """Scores sorted once, so that weighted metrics can be evaluated in O(n) per resample."""

    def __init__(self, y: Sequence[int], score: Sequence[float]):
        s = np.asarray(score, dtype=np.float64)
        self.order = np.argsort(-s, kind="stable")
        ss = s[self.order]
        # index of the last element of each group of tied scores
        self.last = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
        self.y = np.asarray(y)[self.order].astype(np.float64)

    def average_precision(self, w: np.ndarray) -> float:
        """Weighted average precision (Eq. 22) with row weights ``w`` (original row order)."""
        ws = w[self.order]
        tp = np.cumsum(ws * self.y)[self.last]
        fp = np.cumsum(ws * (1.0 - self.y))[self.last]
        total = tp[-1]
        if total <= 0:
            return float("nan")
        precision = tp / np.maximum(tp + fp, 1e-12)
        recall = tp / total
        return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

    def recall_at_k(self, w: np.ndarray, k_percent: float) -> float:
        """Weighted share of positives inside the top ``k_percent`` % of the weighted rows."""
        ws = w[self.order]
        mass = np.cumsum(ws)
        cut = np.searchsorted(mass, mass[-1] * k_percent / 100.0, side="right")
        pos = ws * self.y
        return float(pos[:cut].sum() / pos.sum())


def fast_block_bootstrap(
    y: Sequence[int],
    scores: dict[str, Sequence[float]],
    groups: Sequence[int],
    n_resamples: int = 300,
    block_len: int = 7,
    seed: int = 42,
    k_percent: float = 5.0,
) -> dict[str, np.ndarray]:
    """Moving-block bootstrap over ordered groups (days), implemented with row weights.

    Returns, for every model, an array (n_resamples, 2) with PR-AUC and Recall@k per resample.
    Resampling whole days with replacement is equivalent to weighting each row by the number
    of times its day was drawn, so the scores only need to be sorted once.
    """
    g = np.asarray(groups)
    uniq, g_idx = np.unique(g, return_inverse=True)
    n_groups = len(uniq)
    block_len = max(1, min(block_len, n_groups))
    n_blocks = int(np.ceil(n_groups / block_len))
    sorted_scores = {m: SortedScores(y, s) for m, s in scores.items()}
    rng = np.random.default_rng(seed)
    out = {m: np.empty((n_resamples, 2)) for m in scores}
    for r in range(n_resamples):
        starts = rng.integers(0, n_groups - block_len + 1, size=n_blocks)
        days = (starts[:, None] + np.arange(block_len)[None, :]).ravel()[:n_groups]
        counts = np.bincount(days, minlength=n_groups).astype(np.float64)
        w = counts[g_idx]
        for m, ss in sorted_scores.items():
            out[m][r, 0] = ss.average_precision(w)
            out[m][r, 1] = ss.recall_at_k(w, k_percent)
    return out
