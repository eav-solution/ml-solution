"""Cleaning, features and leakage-safe split, shared by train.py and predict.py.
Features look only at data at or before the snapshot; fitted statistics come from train only."""
import numpy as np
import pandas as pd

SENSORS = ["temp", "vibration", "pressure"]
# Max valid (temp, vibration, pressure) per component type; above it or negative = bad reading
MAX_VALID = {"pump": (200, 15, 4500), "valve": (200, 6, 2500), "actuator": (200, 12, 3500),
             "generator": (200, 25, 400), "sensor_unit": (200, 4, 200)}
CATEGORICALS = ["aircraft_type", "operator", "climate_zone", "component_type", "manufacturer", "part_number"]
FEATURES = (["aircraft_age_years", "avg_cycles_per_day", "cycles_since_install", "cycles_since_shop_visit",
             "prior_removals", "days_since_last_check", "faults_minor_30d", "faults_major_30d",
             "is_new_component", "n_sensors_missing"]
            + [f"{s}{k}" for s in SENSORS for k in ("", "_mean5", "_trend", "_dev")])
TRAIN_END, VAL_START, VAL_END, TEST_START = "2024-12-31", "2025-01-01", "2025-06-30", "2025-07-01"


def load_data():
    return pd.read_csv("data/snapshots.csv", parse_dates=["snapshot_date", "horizon_end_date"])


def add_features(df):
    """Bad readings -> NaN, then backward-looking features per serial."""
    df = df.sort_values(["component_serial", "snapshot_date"]).copy()
    for i, s in enumerate(SENSORS):
        hi = df["component_type"].map(lambda t: MAX_VALID.get(t, (np.inf,) * 3)[i])
        df[s] = df[s].where((df[s] >= 0) & (df[s] <= hi))
    g = df.groupby("component_serial")
    for s in SENSORS:
        df[f"{s}_mean5"] = g[s].rolling(5, min_periods=3).mean().droplevel(0)
        df[f"{s}_trend"] = df.groupby("component_serial")[f"{s}_mean5"].diff(3)
    for f in ("faults_minor", "faults_major"):
        df[f"{f}_30d"] = g[f].rolling(15, min_periods=1).sum().droplevel(0)   # 15 snapshots = 30 days
    df["is_new_component"] = (df["cycles_since_install"] < 50).astype(int)
    df["n_sensors_missing"] = df[SENSORS].isna().sum(axis=1)
    return df.sort_index()


def risk_score(p):
    """Probability -> 0-100 score, truncated to 1 decimal so the shown score and the alert always agree."""
    return np.floor(np.asarray(p) * 1000 + 1e-6) / 10


def fit_prep(train):
    """Fitted on train only: sensor baseline per component type, known category values."""
    return {"baseline": {s: train.groupby("component_type")[s].median() for s in SENSORS},
            "categories": {c: sorted(train[c].astype(str).unique()) for c in CATEGORICALS}}


def apply_prep(df, prep):
    """Model input. Unseen category values (e.g. a new part number) become NaN."""
    X = df.copy()
    for s in SENSORS:
        X[f"{s}_dev"] = X[s] - X["component_type"].map(prep["baseline"][s])
    for c, cats in prep["categories"].items():
        v = X[c].astype(str)
        X[c] = pd.Categorical(v.where(v.isin(cats)), categories=cats)
    return X[FEATURES + CATEGORICALS]


def split(df, holdout):
    """By time, plus held-out aircraft kept out of train. Purge rows whose 30-cycle label window
    (horizon_end_date) reaches into the next period: their label would leak the future."""
    d, h = df["snapshot_date"], df["horizon_end_date"]
    train = df[(d <= TRAIN_END) & (h < VAL_START) & ~df["aircraft_id"].isin(holdout)]
    val = df[(d >= VAL_START) & (d <= VAL_END) & (h < TEST_START)]
    return train, val, df[d >= TEST_START]
