"""History features per component. Each value uses only past snapshots (no leakage)."""

from __future__ import annotations

import pandas as pd

HISTORY_WINDOW_CANDIDATES = (3, 6, 10)  # snapshots; 15 cycles per snapshot


def add_history_features(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    """Add trend and rolling features computed within each component, ordered by cycle.

    `window` is the look-back in snapshots. It is chosen on validation data by the pipeline.
    """
    ordered = frame.sort_values(["component_id", "cycle"]).copy()
    grouped = ordered.groupby("component_id", sort=False)
    for column in ("vibration_rms", "egt_margin"):
        ordered[f"{column}_trend"] = ordered[column] - grouped[column].shift(window)
    ordered["fault_count_trend"] = ordered["fault_count_30c"] - grouped["fault_count_30c"].shift(window)
    ordered["vibration_mean_past"] = grouped["vibration_rms"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean()
    )
    return ordered.sort_index()
