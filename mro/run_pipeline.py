"""End-to-end run with an aircraft-level group split.

Steps: generate data -> group split by aircraft -> choose the history window on validation
-> choose the threshold on validation -> evaluate once on test -> explain -> drift check -> report.

Usage:  python -m mro.run_pipeline
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mro.config import (
    ALERT_SAFETY_MARGIN,
    MAX_ALERTS_PER_100,
    MIN_RECALL,
    N_AIRCRAFT,
    NUMERIC_FEATURES,
    TARGET,
    TOTAL_CYCLES,
    VALIDATION_ALERT_BUDGET,
)
from mro.data_gen import generate_dataset
from mro.evaluation import select_threshold, summarize
from mro.explain import permutation_top_features, shap_top_factors, top_factors
from mro.features import HISTORY_WINDOW_CANDIDATES, add_history_features
from mro.models import build_logistic, build_gradient_boosting, risk_scores
from mro.monitoring import drift_report
from mro.prepare import FittedPreprocessor, fit_preprocessor, positive_rate
from mro.splitting import Splits, assert_group_disjoint, group_split

OUTPUT_DIR = Path(__file__).parent / "output"
REPORT_PATH = Path(__file__).parent / "REPORT.md"


def _prepare(splits: Splits) -> tuple[FittedPreprocessor, dict[str, np.ndarray], dict[str, np.ndarray]]:
    prep = fit_preprocessor(splits.train)
    x = {name: prep.transform(part).to_numpy() for name, part in
         (("train", splits.train), ("valid", splits.valid), ("test", splits.test))}
    y = {name: part[TARGET].to_numpy() for name, part in
         (("train", splits.train), ("valid", splits.valid), ("test", splits.test))}
    return prep, x, y


def _fit_models(x_train: np.ndarray, y_train: np.ndarray) -> dict[str, Any]:
    models = {"logistic_regression": build_logistic(), "gradient_boosting": build_gradient_boosting()}
    for model in models.values():
        model.fit(x_train, y_train)
    return models


def select_history_window(frame: pd.DataFrame) -> tuple[int, dict[int, float]]:
    """Pick the look-back window by validation PR-AUC of the logistic model. Test data is not used."""
    scores: dict[int, float] = {}
    for window in HISTORY_WINDOW_CANDIDATES:
        splits = group_split(add_history_features(frame, window))
        _, x, y = _prepare(splits)
        model = build_logistic().fit(x["train"], y["train"])
        scores[window] = summarize(y["valid"], risk_scores(model, x["valid"]), 0.5)["pr_auc"]
    best = max(scores, key=lambda w: scores[w])
    return best, scores


def run() -> dict[str, Any]:
    raw = generate_dataset(n_aircraft=N_AIRCRAFT, total_cycles=TOTAL_CYCLES)
    window, window_scores = select_history_window(raw)
    frame = add_history_features(raw, window)
    splits = group_split(frame)
    assert_group_disjoint(splits)

    prep, x, y = _prepare(splits)
    models = _fit_models(x["train"], y["train"])
    results: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        valid_scores = risk_scores(model, x["valid"])
        selection = select_threshold(y["valid"], valid_scores, VALIDATION_ALERT_BUDGET, MIN_RECALL)
        test_scores = risk_scores(model, x["test"])
        results[name] = {
            "validation_pr_auc": round(summarize(y["valid"], valid_scores, selection.threshold or 0.0)["pr_auc"], 4),
            "threshold_selection": {
                "threshold": selection.threshold,
                "recall_valid": selection.recall,
                "alerts_per_100_valid": selection.alerts_per_100,
                "meets_constraints": selection.feasible,
            },
            "test": summarize(y["test"], test_scores, selection.threshold or 0.0),
            "test_scores": test_scores,
        }

    best_name = max(results, key=lambda n: results[n]["validation_pr_auc"])
    best = results[best_name]
    summary = {
        "data": {
            "rows": len(raw),
            "aircraft": int(raw["aircraft_id"].nunique()),
            "components": int(raw["component_id"].nunique()),
            "positive_rate_all": round(positive_rate(raw[TARGET]), 4),
            "rows_train": len(splits.train),
            "rows_valid": len(splits.valid),
            "rows_test": len(splits.test),
            "aircraft_train": int(splits.train["aircraft_id"].nunique()),
            "aircraft_valid": int(splits.valid["aircraft_id"].nunique()),
            "aircraft_test": int(splits.test["aircraft_id"].nunique()),
            "positive_rate_test": round(positive_rate(splits.test[TARGET]), 4),
            "positives_test": int(splits.test[TARGET].sum()),
        },
        "alert_budget": {"limit": MAX_ALERTS_PER_100, "validation_budget": VALIDATION_ALERT_BUDGET, "safety_margin": ALERT_SAFETY_MARGIN},
        "history_window": {"selected": window, "validation_pr_auc_by_window": {str(k): round(v, 4) for k, v in window_scores.items()}},
        "best_model": best_name,
        "models": {n: {k: v for k, v in r.items() if k != "test_scores"} for n, r in results.items()},
        "examples": _example_alerts(models["logistic_regression"], splits.test, x["test"],
                                    results["logistic_regression"]["test_scores"],
                                    results["logistic_regression"]["threshold_selection"]["threshold"],
                                    prep.feature_names),
        "examples_gradient_boosting": _example_shap_alerts(
            models["gradient_boosting"], splits.test, x["test"],
            results["gradient_boosting"]["test_scores"],
            results["gradient_boosting"]["threshold_selection"]["threshold"],
            prep.feature_names),
        "global_importance_gradient_boosting": permutation_top_features(
            models["gradient_boosting"], x["valid"], y["valid"], prep.feature_names),
        "drift_test_vs_train": drift_report(splits.train, splits.test, NUMERIC_FEATURES),
    }
    _write_outputs(summary, results, best_name)
    return summary


def _example_alerts(model: Any, test: pd.DataFrame, x_test: np.ndarray,
                    scores: np.ndarray, threshold: float | None,
                    feature_names: tuple[str, ...], n: int = 5) -> list[dict[str, Any]]:
    """Top-scoring test rows with their main risk factors (logistic explanation)."""
    order = np.argsort(scores)[::-1][:n]
    examples = []
    for index in order:
        factors = top_factors(model, x_test[index], feature_names)
        examples.append({
            "component_id": str(test.iloc[index]["component_id"]),
            "aircraft_id": str(test.iloc[index]["aircraft_id"]),
            "cycle": int(test.iloc[index]["cycle"]),
            "risk_score": round(float(scores[index]), 4),
            "flagged": bool(scores[index] >= (threshold or 0.0)),
            "actual_removal_30c": int(test.iloc[index][TARGET]),
            "top_factors": [{"feature": f, "log_odds_contribution": round(c, 3)} for f, c in factors],
        })
    return examples


def _example_shap_alerts(model: Any, test: pd.DataFrame, x_test: np.ndarray,
                         scores: np.ndarray, threshold: float | None,
                         feature_names: tuple[str, ...], n: int = 5) -> list[dict[str, Any]]:
    """Top-scoring test rows explained with SHAP (gradient boosting)."""
    order = np.argsort(scores)[::-1][:n]
    factors = shap_top_factors(model, x_test[order], feature_names)
    return [
        {
            "component_id": str(test.iloc[index]["component_id"]),
            "aircraft_id": str(test.iloc[index]["aircraft_id"]),
            "cycle": int(test.iloc[index]["cycle"]),
            "risk_score": round(float(scores[index]), 4),
            "flagged": bool(scores[index] >= (threshold or 0.0)),
            "actual_removal_30c": int(test.iloc[index][TARGET]),
            "top_factors": [{"feature": f, "log_odds_contribution": round(c, 3)} for f, c in row],
        }
        for index, row in zip(order, factors)
    ]


def _write_outputs(summary: dict[str, Any], results: dict[str, dict[str, Any]], best_name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "results.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    from mro.report import render_report
    REPORT_PATH.write_text(render_report(summary, results, best_name), encoding="utf-8")


if __name__ == "__main__":
    result = run()
    best = result["best_model"]
    metrics = result["models"][best]["test"]
    print(f"History window: {result['history_window']['selected']} snapshots")
    print(f"Best model: {best}")
    print(f"Test recall: {metrics['recall']:.3f}  alerts/100: {metrics['alerts_per_100']:.2f}  PR-AUC: {metrics['pr_auc']:.3f}")
    print(f"Report written to {REPORT_PATH}")
