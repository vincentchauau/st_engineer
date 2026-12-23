"""Explanations for high-risk predictions.

For the logistic model, each feature's contribution to the log-odds is exactly
coefficient x standardized value, so explanations are faithful to the model.
Gradient boosting has no such decomposition here; its global drivers are reported
via permutation importance in the pipeline report instead.
"""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline


def top_factors(pipeline: Pipeline, row: np.ndarray, feature_names: tuple[str, ...],
                k: int = 3) -> list[tuple[str, float]]:
    """Return the k features pushing the risk up most, as (name, log-odds contribution)."""
    scaled = pipeline.named_steps["scale"].transform(row.reshape(1, -1))[0]
    coef = pipeline.named_steps["clf"].coef_[0]
    contributions = coef * scaled
    order = np.argsort(contributions)[::-1][:k]
    return [(feature_names[i], float(contributions[i])) for i in order]


def permutation_top_features(model: object, x: np.ndarray, y: np.ndarray,
                             feature_names: tuple[str, ...], k: int = 8,
                             sample_size: int = 20000, seed: int = 0) -> list[dict[str, float | str]]:
    """Global drivers for models without an exact per-row decomposition (gradient boosting).

    Measures the drop in average precision when each feature is shuffled on a validation sample.
    """
    from sklearn.inspection import permutation_importance

    rng = np.random.default_rng(seed)
    index = rng.choice(len(x), size=min(sample_size, len(x)), replace=False)
    result = permutation_importance(
        model, x[index], y[index], scoring="average_precision", n_repeats=3, random_state=seed
    )
    order = np.argsort(result.importances_mean)[::-1][:k]
    return [
        {"feature": feature_names[i], "pr_auc_drop": round(float(result.importances_mean[i]), 4)}
        for i in order
    ]


def shap_top_factors(model: object, rows: np.ndarray, feature_names: tuple[str, ...],
                     k: int = 3) -> list[list[tuple[str, float]]]:
    """Per-row explanations for tree models via SHAP (TreeExplainer).

    Returns, for each row, the k features that push the risk up most, with their
    contribution in log-odds, the same scale as the logistic explanation.
    """
    import shap

    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(rows))
    result = []
    for row_values in values:
        order = np.argsort(row_values)[::-1][:k]
        result.append([(feature_names[i], float(row_values[i])) for i in order])
    return result
