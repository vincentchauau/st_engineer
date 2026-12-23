"""Synthetic MRO dataset generator.

Simulates aircraft component lifetimes. Each slot on an aircraft holds a component
until it is removed (unscheduled), then a new component is installed. Snapshots are
taken every SNAPSHOT_EVERY cycles while a component is installed. The label is 1 when
the component is removed within the next LABEL_HORIZON cycles.

This is SYNTHETIC data for demonstrating the pipeline; it is not real MRO data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mro.config import (
    COMPONENT_TYPES,
    FAULT_TYPES,
    LABEL_HORIZON,
    SNAPSHOT_EVERY,
)

DEFAULT_SEED = 42


def _simulate_slot(rng: np.random.Generator, aircraft_id: str, slot: int,
                   total_cycles: int, comp_type: str) -> list[dict]:
    """Simulate one aircraft slot across its successive component installs."""
    rows: list[dict] = []
    install_cycle = 0
    generation = 0
    while install_cycle < total_cycles:
        life = int(rng.uniform(1000, 2000))
        removal_cycle = install_cycle + life
        component_id = f"{aircraft_id}-{comp_type[:3].upper()}{slot}-g{generation}"
        base_vibration = rng.normal(0.5, 0.05)
        fault_type = rng.choice(FAULT_TYPES)
        prior_removals = generation
        for cycle in range(install_cycle, min(removal_cycle, total_cycles), SNAPSHOT_EVERY):
            age = cycle - install_cycle
            wear = age / life
            rows.append({
                "aircraft_id": aircraft_id,
                "component_id": component_id,
                "component_type": comp_type,
                "cycle": cycle,
                "cycles_since_install": age,
                "vibration_rms": base_vibration + 2.0 * wear**2 + rng.normal(0, 0.25),
                "egt_margin": 60 - 25 * wear**2 + rng.normal(0, 4),
                "oil_pressure_dev": rng.normal(0, 1) + 0.8 * wear,
                "fault_count_30c": int(rng.poisson(0.2 + 3.0 * wear**3)),
                "dominant_fault_type": fault_type,
                "days_since_maint": float(rng.gamma(2.0, 15.0)),
                "prior_removals": prior_removals,
                "_removal_cycle": removal_cycle,
            })
        install_cycle = removal_cycle
        generation += 1
    return rows


CATEGORICAL_COLUMNS = ("aircraft_id", "component_id", "component_type", "dominant_fault_type")


def generate_dataset(n_aircraft: int = 150, total_cycles: int = 4000,
                     seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Return one row per component snapshot with label `removal_30c`.

    Frames are built per aircraft slot and string columns use the category dtype,
    which keeps memory low for large fleets.
    """
    rng = np.random.default_rng(seed)
    pieces: list[pd.DataFrame] = []
    for index in range(n_aircraft):
        aircraft_id = f"AC{index:03d}"
        for slot, comp_type in enumerate(COMPONENT_TYPES):
            rows = _simulate_slot(rng, aircraft_id, slot, total_cycles, comp_type)
            pieces.append(pd.DataFrame(rows))
    frame = pd.concat(pieces, ignore_index=True)
    del pieces
    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].astype("category")
    cycles_to_removal = frame["_removal_cycle"] - frame["cycle"]
    frame["removal_30c"] = ((cycles_to_removal > 0) & (cycles_to_removal <= LABEL_HORIZON)).astype(int)
    frame = frame.drop(columns=["_removal_cycle"])
    return _inject_data_quality_issues(frame, rng)


def _inject_data_quality_issues(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add missing sensor readings and a few gross outliers, as in real telemetry."""
    frame = frame.copy()
    for column in ("vibration_rms", "egt_margin"):
        mask = rng.random(len(frame)) < 0.03
        frame.loc[mask, column] = np.nan
    outlier_mask = rng.random(len(frame)) < 0.002
    frame.loc[outlier_mask, "oil_pressure_dev"] = frame.loc[outlier_mask, "oil_pressure_dev"] * 50
    return frame.reset_index(drop=True)
