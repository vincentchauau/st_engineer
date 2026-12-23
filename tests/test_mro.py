"""Tests for the MRO pipeline: aircraft-level group split, history features,
preprocessing (missing data, outliers, unseen categories), threshold constraints, and drift metric."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mro.config import NUMERIC_FEATURES, TARGET
from mro.data_gen import generate_dataset
from mro.evaluation import alerts_per_100, recall_at, select_threshold
from mro.features import add_history_features
from mro.monitoring import psi
from mro.prepare import fit_preprocessor
from mro.splitting import assert_group_disjoint, group_split


def _small_frame() -> pd.DataFrame:
    return generate_dataset(n_aircraft=40, total_cycles=2000, seed=7)


@pytest.mark.unit
def test_group_split_never_shares_an_aircraft_or_component_between_splits() -> None:
    splits = group_split(_small_frame())

    assert_group_disjoint(splits)
    assert set(splits.train["aircraft_id"]).isdisjoint(splits.test["aircraft_id"])
    assert set(splits.valid["aircraft_id"]).isdisjoint(splits.test["aircraft_id"])


@pytest.mark.unit
def test_group_split_keeps_every_row_and_all_aircraft_snapshots_together() -> None:
    frame = _small_frame()

    splits = group_split(frame)

    assert len(splits.train) + len(splits.valid) + len(splits.test) == len(frame)
    for part in (splits.train, splits.valid, splits.test):
        assert part.groupby("aircraft_id").size().sum() == len(part)


@pytest.mark.unit
def test_group_split_is_reproducible_for_a_fixed_seed() -> None:
    frame = _small_frame()

    first = group_split(frame, seed=3)
    second = group_split(frame, seed=3)

    assert set(first.test["aircraft_id"]) == set(second.test["aircraft_id"])


@pytest.mark.unit
def test_history_features_use_only_past_snapshots_of_the_same_component() -> None:
    frame = pd.DataFrame({
        "component_id": ["c1"] * 5,
        "aircraft_id": ["a1"] * 5,
        "cycle": [0, 15, 30, 45, 60],
        "vibration_rms": [1.0, 2.0, 3.0, 4.0, 5.0],
        "egt_margin": [50.0] * 5,
        "fault_count_30c": [0, 0, 1, 1, 2],
    })

    out = add_history_features(frame, window=2).sort_values("cycle")

    assert np.isnan(out["vibration_rms_trend"].iloc[0])
    assert out["vibration_rms_trend"].iloc[2] == pytest.approx(3.0 - 1.0)
    assert out["vibration_mean_past"].iloc[2] == pytest.approx(1.5)  # mean of the two previous values only


@pytest.mark.unit
def test_preprocessor_imputes_missing_values_and_clips_outliers_from_train_only() -> None:
    train = pd.DataFrame({
        **{c: np.linspace(0.0, 10.0, 100) for c in NUMERIC_FEATURES},
        "component_type": ["apu"] * 100,
        "dominant_fault_type": ["none"] * 100,
    })
    train.loc[0, "vibration_rms"] = np.nan
    prep = fit_preprocessor(train)
    new = train.head(2).copy()
    new["vibration_rms"] = [np.nan, 1e6]

    matrix = prep.transform(new)

    assert matrix["vibration_rms_missing"].tolist() == [1.0, 0.0]
    assert not matrix["vibration_rms"].isna().any()
    assert matrix["vibration_rms"].max() <= prep.upper["vibration_rms"] + 1e-9


@pytest.mark.unit
def test_unseen_component_type_maps_to_all_zero_category_columns() -> None:
    train = pd.DataFrame({
        **{c: np.arange(10, dtype=float) for c in NUMERIC_FEATURES},
        "component_type": ["apu"] * 10,
        "dominant_fault_type": ["none"] * 10,
    })
    prep = fit_preprocessor(train)

    matrix = prep.transform(train.head(1).assign(component_type="brand_new_part"))

    type_columns = [c for c in matrix.columns if c.startswith("component_type_")]
    assert type_columns and matrix[type_columns].to_numpy().sum() == 0


@pytest.mark.unit
def test_new_component_without_history_gets_finite_features() -> None:
    frame = add_history_features(_small_frame(), window=10)
    first_snapshots = frame[frame["cycles_since_install"] == 0]
    train = frame.drop(columns=[TARGET])
    prep = fit_preprocessor(train)

    matrix = prep.transform(first_snapshots)

    assert len(first_snapshots) > 0
    assert np.isfinite(matrix.to_numpy()).all()


@pytest.mark.unit
def test_selected_threshold_respects_alert_budget() -> None:
    rng = np.random.default_rng(0)
    labels = (rng.random(20000) < 0.02).astype(int)
    scores = rng.random(20000) + labels * 0.5

    result = select_threshold(labels, scores, max_alerts_per_100=5.0, min_recall=0.8)

    assert result.alerts_per_100 <= 5.0
    assert alerts_per_100(scores, result.threshold) <= 5.0 + 1e-9


@pytest.mark.unit
def test_threshold_is_reported_as_infeasible_when_budget_cannot_be_met() -> None:
    labels = np.array([1, 0, 0, 0] * 50)
    scores = np.full(200, 0.5)

    result = select_threshold(labels, scores, max_alerts_per_100=5.0, min_recall=0.8)

    assert result.feasible is False


@pytest.mark.unit
def test_recall_counts_only_flagged_positives() -> None:
    value = recall_at(np.array([1, 1, 1, 0]), np.array([0.9, 0.2, 0.8, 0.95]), threshold=0.5)

    assert value == pytest.approx(2 / 3)


@pytest.mark.unit
def test_psi_is_near_zero_for_same_distribution_and_large_for_shift() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 5000)

    assert psi(base, rng.normal(0, 1, 5000)) < 0.1
    assert psi(base, rng.normal(2, 1, 5000)) > 0.25
