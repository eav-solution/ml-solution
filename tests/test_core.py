"""Unit tests for the parts that are easy to get wrong: leakage, cleaning, KPI maths, robust scoring."""
import joblib
import numpy as np
import pandas as pd

from features import add_features, split
from generate_data import generate
from predict import score
from train import choose_threshold, kpi, psi


def _serial(vib):
    """One pump serial with a given vibration history, one snapshot every 2 days."""
    return pd.DataFrame({
        "snapshot_date": pd.date_range("2023-01-01", periods=len(vib), freq="2D"),
        "component_serial": "S1", "component_type": "pump",
        "temp": 50.0, "vibration": vib, "pressure": 1000.0,
        "faults_minor": 0, "faults_major": 0, "cycles_since_install": 10,
    })


def test_bad_readings_dropped_and_no_look_ahead():
    a = add_features(_serial([1., 2., 3., 4., 5., 6., -1., 30.]))
    b = add_features(_serial([1., 2., 3., 4., 5., 6., -1., 999.]))

    # negative reading, and 30 > pump vibration limit (a x10 glitch): both become missing
    assert a["vibration"].isna().tolist()[-2:] == [True, True]

    # changing a future value must not change a past feature; rising vibration = positive trend
    assert a.loc[5, "vibration_trend"] == b.loc[5, "vibration_trend"] > 0


def test_split_purges_and_holds_out():
    df = pd.DataFrame({
        "snapshot_date": pd.to_datetime(["2024-12-20", "2024-12-30", "2025-03-01", "2025-08-01"]),
        "horizon_end_date": pd.to_datetime(["2024-12-26", "2025-01-05", "2025-03-07", "2025-08-07"]),
        "aircraft_id": ["A1", "A1", "A9", "A1"],
    })
    tr, va, te = split(df, {"A9"})

    # 2024-12-30 is purged: its label window ends in 2025 (validation period)
    assert len(tr) == 1 and len(va) == 1 and len(te) == 1


def _events():
    """1 scoring date, 200 components, 5 removal events (rows 0-4)."""
    d = pd.DataFrame({"snapshot_date": pd.Timestamp("2025-07-01"),
                      "label": [1] * 5 + [0] * 195,
                      "removal_id": [f"R{i}" for i in range(5)] + [None] * 195})
    s = np.zeros(200)
    s[:4] = 90      # 4 removals score high
    s[4] = 60       # 1 removal scores medium...
    s[10] = 60      # ...as does 1 healthy component
    return d, s


def test_kpi_and_cheapest_threshold():
    d, s = _events()

    # threshold 90: 4 of 5 removals caught, 4 alerts out of 200 components
    assert kpi(d, s, 90)["event_recall"] == 0.8 and kpi(d, s, 90)["alert_rate_mean"] == 0.02

    # threshold 60 catches all 5 for one extra false alarm: a $50k miss costs more than a $1.5k false alarm
    assert choose_threshold(d, s) == 60


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)

    # same distribution -> stable; shifted by one standard deviation -> drift
    assert psi(a, rng.normal(size=5000)) < 0.05 < 0.2 < psi(a, rng.normal(1, size=5000))


def test_scores_missing_sensors_and_unseen_part_number():
    df = add_features(generate(n_aircraft=3, seed=1)[0]).tail(20)
    df.iloc[0, df.columns.get_indexer(["temp", "vibration", "pressure"])] = np.nan   # all sensors down
    df.iloc[1, df.columns.get_loc("part_number")] = "NEVER_SEEN"                     # new part number

    bundle = joblib.load("artifacts/model_lgbm.joblib")
    out = score(bundle, df)

    # every row still gets a valid score, and the alert flag matches the displayed score
    assert out["risk_score"].between(0, 100).all()
    assert (out["alert"] == (out["risk_score"] >= bundle["threshold"])).all()
