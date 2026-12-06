import numpy as np
import pandas as pd
from features import clean, add_features, split, fit_category_maps, apply_category_maps


def _serial(vals, faults_major=None, serial="S1", start="2023-01-01"):
    n = len(vals)
    return pd.DataFrame({
        "snapshot_date": pd.date_range(start, periods=n, freq="2D"),
        "component_serial": serial, "position_id": "P1", "aircraft_id": "A1", "component_type": "pump",
        "temp": 50.0, "vibration": vals, "pressure": 1000.0,
        "faults_minor": 0, "faults_major": faults_major or [0] * n,
        "cycles_since_install": np.arange(n) * 10,
    })


EMPTY_REM = pd.DataFrame({"removal_id": pd.Series(dtype=str), "position_id": pd.Series(dtype=str),
                          "removal_date": pd.Series(dtype="datetime64[ns]"),
                          "removal_type": pd.Series(dtype=str)})


def test_impossible_values_become_nan():
    df = clean(_serial([1.0, -5.0, 999.0]))
    assert df["vibration"].isna().tolist() == [False, True, True]


def test_rolling_features_do_not_look_ahead():
    a = add_features(_serial([1., 2., 3., 4., 5.]), EMPTY_REM)
    b = add_features(_serial([1., 2., 3., 4., 500.]), EMPTY_REM)
    assert a.loc[3, "vibration_mean5"] == b.loc[3, "vibration_mean5"]
    assert a.loc[3, "vibration_slope5"] == b.loc[3, "vibration_slope5"]
    assert a.loc[4, "vibration_slope5"] > 0


def test_fault_window_30_days():
    f = add_features(_serial([1.] * 20, faults_major=[1] + [0] * 19), EMPTY_REM)
    assert f.loc[0, "faults_major_30d"] == 1
    assert f.loc[16, "faults_major_30d"] == 0          # day 32 > 30 days


def test_position_history_counts_only_past_removals():
    rem = pd.DataFrame({"removal_id": ["R1"], "position_id": ["P1"],
                        "removal_date": [pd.Timestamp("2023-01-05")], "removal_type": ["unscheduled"]})
    f = add_features(_serial([1.] * 5), rem)
    assert f["position_prior_unsched_removals"].tolist() == [0, 0, 0, 1, 1]


def test_split_purges_and_holds_out_aircraft():
    df = pd.DataFrame({
        "snapshot_date": pd.to_datetime(["2024-12-20", "2024-12-30", "2025-03-01", "2025-08-01", "2025-08-01"]),
        "horizon_end_date": pd.to_datetime(["2024-12-26", "2025-01-05", "2025-03-07", "2025-08-07", "2025-08-07"]),
        "aircraft_id": ["A1", "A1", "A1", "A1", "A9"],
    })
    tr, va, te = split(df, holdout={"A9"})
    assert tr["snapshot_date"].tolist() == [pd.Timestamp("2024-12-20")]   # 12-30 row is purged
    assert "A9" not in set(tr["aircraft_id"])
    assert len(va) == 1 and len(te) == 2


def test_unknown_category_maps_to_other():          # Review Focus 1
    train = pd.DataFrame({c: ["x"] * 99 + ["rare"] for c in
                          ["aircraft_type", "operator", "climate_zone", "component_type", "manufacturer", "part_number"]})
    maps = fit_category_maps(train, min_frac=0.05)
    new = apply_category_maps(train.head(2).assign(part_number=["x", "NEVER_SEEN"]), maps)
    assert new["part_number"].astype(str).tolist() == ["x", "other"]


def test_x10_outliers_caught_per_component_type():
    # x10 misreads: vibration 30 is impossible for a pump (baseline ~3) but 12 is valid;
    # pressure 2000 is impossible for a generator (baseline ~200) but valid for a valve
    df = pd.DataFrame({"component_type": ["pump", "pump", "generator", "valve"],
                       "temp": 50.0, "vibration": [30.0, 12.0, 4.0, 1.0],
                       "pressure": [3000.0, 3000.0, 2000.0, 2000.0]})
    out = clean(df)
    assert out["vibration"].isna().tolist() == [True, False, False, False]
    assert out["pressure"].isna().tolist() == [False, False, True, False]
