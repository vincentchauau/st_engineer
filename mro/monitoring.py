"""Drift monitoring with the Population Stability Index (PSI).

PSI compares a feature's live distribution with its training distribution:
< 0.1 stable, 0.1-0.25 moderate shift (watch), > 0.25 significant shift (retrain review).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PSI_WATCH = 0.10
PSI_ALERT = 0.25
_EPS = 1e-6


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI between two samples, using decile edges from the expected (training) sample."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    expected_share = np.histogram(expected, bins=edges)[0] / len(expected)
    actual_share = np.histogram(actual, bins=edges)[0] / len(actual)
    expected_share = np.clip(expected_share, _EPS, None)
    actual_share = np.clip(actual_share, _EPS, None)
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))


def drift_report(train: pd.DataFrame, live: pd.DataFrame, columns: tuple[str, ...]) -> dict[str, dict[str, float | str]]:
    """PSI and status per numeric column."""
    report: dict[str, dict[str, float | str]] = {}
    for column in columns:
        value = psi(train[column].to_numpy(dtype=float), live[column].to_numpy(dtype=float))
        status = "alert" if value >= PSI_ALERT else "watch" if value >= PSI_WATCH else "stable"
        report[column] = {"psi": round(value, 4), "status": status}
    return report
