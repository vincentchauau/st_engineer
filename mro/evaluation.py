"""Metrics and MRO-oriented threshold selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float | None
    recall: float | None
    alerts_per_100: float | None
    feasible: bool


def alerts_per_100(scores: np.ndarray, threshold: float) -> float:
    """Alerts raised per 100 evaluated component snapshots."""
    return 100.0 * float(np.mean(scores >= threshold)) if len(scores) else 0.0


def recall_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Share of actual removals that are flagged."""
    positives = labels == 1
    if not positives.any():
        return 0.0
    return float(np.mean(scores[positives] >= threshold))


def summarize(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """All headline metrics for one threshold."""
    return {
        "pr_auc": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "recall": recall_at(labels, scores, threshold),
        "alerts_per_100": alerts_per_100(scores, threshold),
        "threshold": float(threshold),
    }


def select_threshold(labels: np.ndarray, scores: np.ndarray,
                     max_alerts_per_100: float, min_recall: float) -> ThresholdResult:
    """Pick the threshold on validation data.

    Among thresholds that stay within the alert budget, take the highest recall
    (fewest alerts on ties). If none meets the budget, return the best-effort
    threshold with feasible=False so the report states the shortfall.
    """
    candidates = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 1001)))
    best: ThresholdResult | None = None
    for threshold in candidates:
        rate = alerts_per_100(scores, threshold)
        if rate > max_alerts_per_100:
            continue
        recall = recall_at(labels, scores, threshold)
        if best is None or recall > best.recall or (recall == best.recall and rate < best.alerts_per_100):
            best = ThresholdResult(float(threshold), recall, rate, recall >= min_recall)
    if best is not None:
        return best
    fallback = float(np.max(scores)) + 1e-9
    return ThresholdResult(fallback, recall_at(labels, scores, fallback), 0.0, False)
