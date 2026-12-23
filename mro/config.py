"""Shared constants for the MRO pipeline."""

LABEL_HORIZON = 30          # flight cycles ahead for the removal label
SNAPSHOT_EVERY = 15         # cycles between component snapshots
COMPONENT_TYPES = (
    "fuel_pump",
    "apu",
    "hydraulic_pump",
    "bleed_valve",
)
FAULT_TYPES = ("none", "sensor", "leak", "overheat", "electrical")

NUMERIC_FEATURES = (
    "cycles_since_install",
    "vibration_rms",
    "egt_margin",
    "oil_pressure_dev",
    "fault_count_30c",
    "days_since_maint",
    "vibration_rms_trend",
    "egt_margin_trend",
    "fault_count_trend",
    "vibration_mean_past",
)
CATEGORICAL_FEATURES = ("component_type", "dominant_fault_type")
TARGET = "removal_30c"
ID_COLUMNS = ("aircraft_id", "component_id", "cycle")

# Group split by aircraft: whole aircraft go to exactly one split (no aircraft or component leakage).
VALID_AIRCRAFT_FRACTION = 0.15
TEST_AIRCRAFT_FRACTION = 0.15
SPLIT_SEED = 7
N_AIRCRAFT = 400
TOTAL_CYCLES = 4000

MAX_ALERTS_PER_100 = 5.0
# Threshold is chosen against a tighter budget on validation, so the test alert rate
# (which varies between groups) stays within the 5 per 100 limit.
ALERT_SAFETY_MARGIN = 0.5
VALIDATION_ALERT_BUDGET = MAX_ALERTS_PER_100 - ALERT_SAFETY_MARGIN
MIN_RECALL = 0.80
