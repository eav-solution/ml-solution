"""Cleaning, features and leakage-safe split, shared by train.py and predict.py.

Two rules keep the evaluation honest:
- features look only at data at or BEFORE the snapshot date (no peeking into the future);
- every fitted statistic (baselines, category lists) comes from the training set only.
"""
import numpy as np
import pandas as pd

SENSORS = ["temp", "vibration", "pressure"]

# Highest physically possible reading per component type: (temp, vibration, pressure).
# A reading above it, or a negative one, is a sensor error (e.g. a x10 glitch) and becomes NaN.
# Limits differ per type: a x10 reading on a low-vibration valve would pass a single fleet-wide limit.
MAX_VALID = {
    "pump":        (200, 15, 4500),
    "valve":       (200, 6, 2500),
    "actuator":    (200, 12, 3500),
    "generator":   (200, 25, 400),
    "sensor_unit": (200, 4, 200),
}

CATEGORICALS = ["aircraft_type", "operator", "climate_zone", "component_type", "manufacturer", "part_number"]

# Numeric model inputs. Ids, dates, label and horizon_end_date are never inputs (leakage or meaningless).
FEATURES = (
    # usage and maintenance history
    ["aircraft_age_years", "avg_cycles_per_day", "cycles_since_install", "cycles_since_shop_visit",
     "prior_removals", "days_since_last_check",
     # fault codes and data-quality signals
     "faults_minor_30d", "faults_major_30d", "is_new_component", "n_sensors_missing"]
    # per sensor: raw reading, 5-snapshot mean, trend, deviation from the component-type baseline
    + [f"{s}{k}" for s in SENSORS for k in ("", "_mean5", "_trend", "_dev")]
)

# Time split: train on 2023-2024, tune on H1 2025, report on H2 2025
TRAIN_END, VAL_START, VAL_END, TEST_START = "2024-12-31", "2025-01-01", "2025-06-30", "2025-07-01"


def load_data():
    return pd.read_csv("data/snapshots.csv", parse_dates=["snapshot_date", "horizon_end_date"])


def add_features(df):
    """Bad readings -> NaN, then backward-looking features per serial."""
    # Rolling windows below must run over each serial's own history, in date order
    df = df.sort_values(["component_serial", "snapshot_date"]).copy()

    # 1) Cleaning: impossible readings become missing (high but possible readings are kept)
    for i, s in enumerate(SENSORS):
        hi = df["component_type"].map(lambda t: MAX_VALID.get(t, (np.inf,) * 3)[i])
        df[s] = df[s].where((df[s] >= 0) & (df[s] <= hi))

    g = df.groupby("component_serial")

    # 2) Sensor level and trend. Rolling windows only look backwards, so no future data leaks in.
    #    mean5 needs 3 of the last 5 readings, so a short sensor gap does not erase it.
    #    trend = how much mean5 moved over the last 3 snapshots (degradation shows up as a rise).
    for s in SENSORS:
        df[f"{s}_mean5"] = g[s].rolling(5, min_periods=3).mean().droplevel(0)
        df[f"{s}_trend"] = df.groupby("component_serial")[f"{s}_mean5"].diff(3)

    # 3) Fault codes in the last 30 days. Snapshots are every 2 days, so 15 snapshots = 30 days.
    for f in ("faults_minor", "faults_major"):
        df[f"{f}_30d"] = g[f].rolling(15, min_periods=1).sum().droplevel(0)

    # 4) Flags for the hard cases: brand-new units and units with sensors not reporting
    df["is_new_component"] = (df["cycles_since_install"] < 50).astype(int)
    df["n_sensors_missing"] = df[SENSORS].isna().sum(axis=1)

    return df.sort_index()


def risk_score(p):
    """Probability -> 0-100 score, truncated to 1 decimal.
    Alerts compare this exact number, so the score an engineer sees always agrees with the alert flag."""
    return np.floor(np.asarray(p) * 1000 + 1e-6) / 10


def fit_prep(train):
    """Statistics learned from the training set only, saved with the model."""
    return {
        # normal sensor level per component type (a pump runs hotter than a valve)
        "baseline": {s: train.groupby("component_type")[s].median() for s in SENSORS},
        # category values seen in training
        "categories": {c: sorted(train[c].astype(str).unique()) for c in CATEGORICALS},
    }


def apply_prep(df, prep):
    """Build the model input table from features + the fitted statistics."""
    X = df.copy()

    # Deviation from the normal level of the same component type
    for s in SENSORS:
        X[f"{s}_dev"] = X[s] - X["component_type"].map(prep["baseline"][s])

    # Fixed category lists. A value never seen in training (e.g. a new part number) becomes missing,
    # which LightGBM handles as NaN and one-hot encoding ignores: scoring never crashes on it.
    for c, cats in prep["categories"].items():
        v = X[c].astype(str)
        X[c] = pd.Categorical(v.where(v.isin(cats)), categories=cats)

    return X[FEATURES + CATEGORICALS]


def split(df, holdout):
    """Leakage-safe split.
    - Time: train < validation < test, never a random split (consecutive snapshots are near-duplicates).
    - Purge: drop rows whose 30-cycle label window (horizon_end_date) reaches into the next period,
      because their label already 'knows' what happens there.
    - Aircraft: held-out aircraft never appear in train, so we can check the model generalises to new tails."""
    d, h = df["snapshot_date"], df["horizon_end_date"]
    train = df[(d <= TRAIN_END) & (h < VAL_START) & ~df["aircraft_id"].isin(holdout)]
    val = df[(d >= VAL_START) & (d <= VAL_END) & (h < TEST_START)]
    test = df[d >= TEST_START]
    return train, val, test
