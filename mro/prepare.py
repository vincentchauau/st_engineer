"""Preprocessing fitted on the training period only (no leakage from validation/test).

- Numeric: missing values -> train median, plus a `<col>_missing` indicator;
  outliers clipped to the train 1st/99th percentiles.
- Categorical: one-hot; unseen categories (e.g. a new component type) map to all zeros.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mro.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass(frozen=True)
class FittedPreprocessor:
    medians: dict[str, float]
    lower: dict[str, float]
    upper: dict[str, float]
    categories: dict[str, tuple[str, ...]]
    feature_names: tuple[str, ...] = field(default=())

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return a numeric feature matrix with the same columns as at fit time."""
        numeric = pd.DataFrame(index=frame.index)
        for column in NUMERIC_FEATURES:
            values = frame[column].astype(float)
            numeric[f"{column}_missing"] = values.isna().astype(float)
            values = values.fillna(self.medians[column])
            numeric[column] = values.clip(self.lower[column], self.upper[column])
        dummies = [
            pd.get_dummies(frame[column].astype(str), prefix=column, dtype=float)
            .reindex(columns=[f"{column}_{c}" for c in self.categories[column]], fill_value=0.0)
            for column in CATEGORICAL_FEATURES
        ]
        matrix = pd.concat([numeric, *dummies], axis=1)
        return matrix.reindex(columns=list(self.feature_names), fill_value=0.0)


def fit_preprocessor(train: pd.DataFrame) -> FittedPreprocessor:
    """Learn medians, clipping bounds and category vocabularies from training rows."""
    medians: dict[str, float] = {}
    lower: dict[str, float] = {}
    upper: dict[str, float] = {}
    for column in NUMERIC_FEATURES:
        values = train[column].astype(float)
        medians[column] = float(values.median())
        lower[column] = float(values.quantile(0.01))
        upper[column] = float(values.quantile(0.99))
    categories = {
        column: tuple(sorted(train[column].astype(str).unique()))
        for column in CATEGORICAL_FEATURES
    }
    names = [f"{c}_missing" for c in NUMERIC_FEATURES] + list(NUMERIC_FEATURES)
    names += [f"{col}_{cat}" for col in CATEGORICAL_FEATURES for cat in categories[col]]
    return FittedPreprocessor(medians, lower, upper, categories, tuple(names))


def positive_rate(labels: pd.Series) -> float:
    """Share of positive labels; used to report class imbalance."""
    return float(np.mean(labels)) if len(labels) else 0.0
