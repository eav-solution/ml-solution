"""Data cleaning, feature engineering, train/validation/test split.

Shared by train.py and predict.py so training and scoring process data IDENTICALLY.
Leakage rules: every feature uses only data at or BEFORE the snapshot date;
every statistic (medians, categories...) is fitted on the training set only.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SENSORS = ["temp", "vibration", "pressure"]
# Physically valid range PER COMPONENT TYPE (~1.5-5x the baseline level);
# outside the range = bad sensor reading (negative, x10...) -> treated as missing
VALID_RANGES = {
    "vibration": {"pump": (0, 15), "valve": (0, 6), "actuator": (0, 12),
                  "generator": (0, 25), "sensor_unit": (0, 4)},
    "pressure":  {"pump": (0, 4500), "valve": (0, 2500), "actuator": (0, 3500),
                  "generator": (0, 400), "sensor_unit": (0, 200)},
}
FALLBACK_RANGES = {"temp": (-60, 200), "vibration": (0, 50), "pressure": (0, 5000)}   # temp + unknown types
CATEGORICALS = ["aircraft_type", "operator", "climate_zone", "component_type", "manufacturer", "part_number"]

TRAIN_END = "2024-12-31"
VAL_START = "2025-01-01"
VAL_END = "2025-06-30"
TEST_START = "2025-07-01"

NUMERIC_FEATURES = (
    ["aircraft_age_years", "avg_cycles_per_day", "cycles_since_install", "cycles_since_shop_visit",
     "prior_removals", "days_since_last_check"]
    + SENSORS
    + [f"{s}_{k}" for s in SENSORS for k in ("mean5", "slope5", "dev")]
    + ["faults_minor_30d", "faults_major_30d", "faults_minor_90d", "faults_major_90d",
       "days_since_last_fault", "history_length", "is_new_component", "n_sensors_missing",
       "position_prior_unsched_removals"]
)
# Not model inputs: ids, dates, label, removal_id, horizon_end_date (leakage or meaningless)


def load_data(data_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    snaps = pd.read_csv(f"{data_dir}/snapshots.csv", parse_dates=["snapshot_date", "horizon_end_date"])
    rem = pd.read_csv(f"{data_dir}/removals.csv", parse_dates=["removal_date"])
    return snaps, rem


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Impossible sensor values (negative, too large) -> NaN. High but valid values are kept."""
    df = df.copy()
    ctype = df["component_type"].astype(str)
    for s in SENSORS:
        by_type = VALID_RANGES.get(s, {})
        lo = ctype.map({t: r[0] for t, r in by_type.items()}).fillna(FALLBACK_RANGES[s][0])
        hi = ctype.map({t: r[1] for t, r in by_type.items()}).fillna(FALLBACK_RANGES[s][1])
        df[s] = df[s].where((df[s] >= lo) & (df[s] <= hi))
    return df


def to_risk_score(p) -> np.ndarray:
    """Model probability -> risk score 0-100, TRUNCATED (not rounded) to 1 decimal.
    Alerts compare this displayed number, so '>= threshold' always matches what the user sees."""
    return np.floor(np.asarray(p, dtype=float) * 1000 + 1e-6) / 10


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip outliers to the 1% / 99% percentiles of TRAIN (Logistic Regression only).
    Lives in this module (not train.py) so the saved model can be loaded from other scripts."""

    def __init__(self, low: float = 0.01, high: float = 0.99):
        self.low, self.high = low, high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.low, axis=0)
        self.hi_ = np.nanquantile(X, self.high, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)   # NaN stays NaN

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


def _rolling_slope(df: pd.DataFrame, col: str, window: int = 5) -> pd.Series:
    """OLS slope of `col` over snapshot order in the last `window` snapshots (NaN ignored).
    slope = (n*Σty - Σt*Σy) / (n*Σt² - (Σt)²), needs at least 3 points."""
    y = df[col]
    t = df.groupby("component_serial").cumcount().astype(float).where(y.notna())
    parts = pd.DataFrame({"n": y.notna().astype(float), "t": t, "y": y, "ty": t * y, "tt": t * t,
                          "component_serial": df["component_serial"]})
    s = (parts.groupby("component_serial")[["n", "t", "y", "ty", "tt"]]
         .rolling(window, min_periods=1).sum().reset_index(level=0, drop=True))
    denom = s["n"] * s["tt"] - s["t"] ** 2
    slope = (s["n"] * s["ty"] - s["t"] * s["y"]) / denom.replace(0, np.nan)
    return slope.where(s["n"] >= 3)


def add_features(df: pd.DataFrame, removals: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["snapshot_date"] = df["snapshot_date"].astype("datetime64[ns]")
    df = df.sort_values(["component_serial", "snapshot_date"])
    g = df.groupby("component_serial")

    # Sensors: mean of the last 5 snapshots + trend (slope)
    for s in SENSORS:
        df[f"{s}_mean5"] = g[s].rolling(5, min_periods=3).mean().reset_index(level=0, drop=True)
        df[f"{s}_slope5"] = _rolling_slope(df, s)

    # Fault codes: counts over the last 30 / 90 days (backward-looking only)
    for w in (30, 90):
        r = (df.groupby("component_serial").rolling(f"{w}D", on="snapshot_date")[["faults_minor", "faults_major"]]
             .sum().reset_index(level=0, drop=True))
        df[f"faults_minor_{w}d"] = r["faults_minor"].to_numpy()
        df[f"faults_major_{w}d"] = r["faults_major"].to_numpy()
    last_fault = df["snapshot_date"].where((df["faults_minor"] + df["faults_major"]) > 0)
    last_fault = last_fault.groupby(df["component_serial"]).ffill()
    df["days_since_last_fault"] = (df["snapshot_date"] - last_fault).dt.days

    # History / new component
    df["history_length"] = g.cumcount()
    df["is_new_component"] = (df["cycles_since_install"] < 50).astype(int)
    df["n_sensors_missing"] = df[SENSORS].isna().sum(axis=1)

    # Unscheduled removals at the same position BEFORE the snapshot (removal_date < snapshot_date)
    r = removals[removals["removal_type"] == "unscheduled"][["position_id", "removal_date"]].copy()
    r["removal_date"] = r["removal_date"].astype("datetime64[ns]")
    r = r.sort_values("removal_date")
    r["position_prior_unsched_removals"] = r.groupby("position_id").cumcount() + 1
    df = df.reset_index().sort_values("snapshot_date")
    df = pd.merge_asof(df, r, left_on="snapshot_date", right_on="removal_date", by="position_id",
                       allow_exact_matches=False).drop(columns="removal_date")
    df["position_prior_unsched_removals"] = df["position_prior_unsched_removals"].fillna(0).astype(int)
    return df.set_index("index").sort_index().rename_axis(None)


def fit_baselines(train: pd.DataFrame) -> dict:
    """Baseline (median) of each sensor per component type, computed on train only."""
    return {s: train.groupby("component_type")[s].median().to_dict() for s in SENSORS}


def apply_baselines(df: pd.DataFrame, baselines: dict) -> pd.DataFrame:
    df = df.copy()
    for s in SENSORS:
        df[f"{s}_dev"] = df[s] - df["component_type"].astype(str).map(baselines[s])
    return df


def fit_category_maps(train: pd.DataFrame, min_frac: float = 0.01) -> dict[str, list[str]]:
    """Keep values with >= min_frac of train; the rest (and unseen values at scoring time) -> 'other'."""
    maps = {}
    for c in CATEGORICALS:
        vc = train[c].astype(str).value_counts(normalize=True)
        maps[c] = sorted(vc[vc >= min_frac].index.tolist())
    return maps


def apply_category_maps(df: pd.DataFrame, maps: dict) -> pd.DataFrame:
    df = df.copy()
    for c, keep in maps.items():
        v = df[c].astype(str)
        df[c] = pd.Categorical(v.where(v.isin(keep), "other"), categories=keep + ["other"])
    return df


def pick_holdout_aircraft(aircraft_ids, frac: float = 0.15, seed: int = 42) -> set[str]:
    ids = np.array(sorted(set(aircraft_ids)))
    rng = np.random.default_rng(seed)
    return set(rng.choice(ids, size=int(round(frac * len(ids))), replace=False).tolist())


def split(df: pd.DataFrame, holdout: set[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Time-based split + a held-out group of aircraft.
    Purge: drop rows whose label window (horizon_end_date) reaches into the next period, because that label 'sees' the future."""
    d, h = df["snapshot_date"], df["horizon_end_date"]
    train = df[(d <= TRAIN_END) & (h < VAL_START) & ~df["aircraft_id"].isin(holdout)]
    val = df[(d >= VAL_START) & (d <= VAL_END) & (h < TEST_START)]
    test = df[d >= TEST_START]
    return train, val, test
