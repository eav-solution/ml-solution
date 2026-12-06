"""Tests for what is easy to get wrong: leakage, cleaning, KPI maths, robust scoring."""
import joblib
import numpy as np
import pandas as pd

from features import add_features, split
from generate_data import generate
from predict import score
from train import choose_threshold, kpi, psi


def test_bad_readings_dropped_and_no_look_ahead():
    serial = lambda vib: pd.DataFrame({
        "snapshot_date": pd.date_range("2023-01-01", periods=len(vib), freq="2D"), "component_serial": "S1",
        "component_type": "pump", "temp": 50.0, "vibration": vib, "pressure": 1000.0,
        "faults_minor": 0, "faults_major": 0, "cycles_since_install": 10})
    a = add_features(serial([1., 2., 3., 4., 5., 6., -1., 30.]))
    b = add_features(serial([1., 2., 3., 4., 5., 6., -1., 999.]))
    assert a["vibration"].isna().tolist()[-2:] == [True, True]          # negative, x10 above pump limit
    assert a.loc[5, "vibration_trend"] == b.loc[5, "vibration_trend"] > 0  # future value changes nothing


def test_split_purges_and_holds_out():
    df = pd.DataFrame({"snapshot_date": pd.to_datetime(["2024-12-20", "2024-12-30", "2025-03-01", "2025-08-01"]),
                       "horizon_end_date": pd.to_datetime(["2024-12-26", "2025-01-05", "2025-03-07", "2025-08-07"]),
                       "aircraft_id": ["A1", "A1", "A9", "A1"]})
    tr, va, te = split(df, {"A9"})
    assert len(tr) == 1 and len(va) == 1 and len(te) == 1               # 2024-12-30: label window crosses


def test_kpi_and_cheapest_threshold():
    d = pd.DataFrame({"snapshot_date": pd.Timestamp("2025-07-01"), "label": [1] * 5 + [0] * 195,
                      "removal_id": [f"R{i}" for i in range(5)] + [None] * 195})
    s = np.zeros(200); s[:4] = 90; s[4] = 60; s[10] = 60
    assert kpi(d, s, 90)["event_recall"] == 0.8 and kpi(d, s, 90)["alert_rate_mean"] == 0.02
    assert choose_threshold(d, s) == 60       # 1 extra false alarm ($1.5k) beats 1 missed removal ($50k)
    # Segment: event R0 has a row in the segment (no alert there) but is caught on its other snapshot
    e = pd.DataFrame({"snapshot_date": pd.to_datetime(["2025-07-01", "2025-07-03"]), "label": 1, "removal_id": "R0"})
    assert kpi(e, [0, 95], 90, seg=pd.Series([True, False]))["event_recall"] == 1


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.05 < 0.2 < psi(a, rng.normal(1, size=5000))


def test_scores_missing_sensors_and_unseen_part_number():
    df = add_features(generate(n_aircraft=3, seed=1)[0]).tail(20)
    df.iloc[0, df.columns.get_indexer(["temp", "vibration", "pressure"])] = np.nan
    df.iloc[1, df.columns.get_loc("part_number")] = "NEVER_SEEN"
    bundle = joblib.load("artifacts/model_lgbm.joblib")
    out = score(bundle, df)
    assert out["risk_score"].between(0, 100).all()
    assert (out["alert"] == (out["risk_score"] >= bundle["threshold"])).all()
