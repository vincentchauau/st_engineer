"""Leakage-free group split by aircraft.

Every aircraft (and therefore all of its components and their snapshots) goes to exactly
one of train / validation / test. Features use only past snapshots of the same component,
so no information from a test aircraft can reach training.

Why aircraft-level and not only time-based: the same aircraft and components appear in
every period of a time split, so a model can memorise aircraft-specific patterns and the
reported metrics would be optimistic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mro.config import SPLIT_SEED, TEST_AIRCRAFT_FRACTION, VALID_AIRCRAFT_FRACTION


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def group_split(
    frame: pd.DataFrame,
    valid_fraction: float = VALID_AIRCRAFT_FRACTION,
    test_fraction: float = TEST_AIRCRAFT_FRACTION,
    seed: int = SPLIT_SEED,
) -> Splits:
    """Assign whole aircraft to train, validation or test, at random but reproducibly."""
    aircraft = np.array(sorted(frame["aircraft_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(aircraft)
    n_test = max(1, round(len(aircraft) * test_fraction))
    n_valid = max(1, round(len(aircraft) * valid_fraction))
    test_ids = set(aircraft[:n_test])
    valid_ids = set(aircraft[n_test:n_test + n_valid])
    ids = frame["aircraft_id"]
    return Splits(
        train=frame[~ids.isin(test_ids | valid_ids)],
        valid=frame[ids.isin(valid_ids)],
        test=frame[ids.isin(test_ids)],
    )


def assert_group_disjoint(splits: Splits) -> None:
    """Raise if any aircraft or component appears in more than one split."""
    for column in ("aircraft_id", "component_id"):
        sets = [set(part[column]) for part in (splits.train, splits.valid, splits.test)]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise ValueError(f"Splits share {column} values")
