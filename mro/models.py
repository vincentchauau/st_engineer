"""Candidate models. Both use class weighting to cope with the ~2% positive rate."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_logistic() -> Pipeline:
    """Scaled logistic regression. Its coefficients make per-alert explanations exact."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


def build_gradient_boosting() -> HistGradientBoostingClassifier:
    """Histogram gradient boosting; handles nonlinear wear effects."""
    return HistGradientBoostingClassifier(
        class_weight="balanced",
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=31,
        early_stopping=False,
        random_state=0,
    )


def train_models(x_train: np.ndarray, y_train: np.ndarray) -> dict[str, object]:
    """Fit every candidate on the training period and return them by name."""
    models = {
        "logistic_regression": build_logistic(),
        "gradient_boosting": build_gradient_boosting(),
    }
    for model in models.values():
        model.fit(x_train, y_train)
    return models


def risk_scores(model: object, x: np.ndarray) -> np.ndarray:
    """Probability of removal within the horizon, one value per row."""
    return model.predict_proba(x)[:, 1]
