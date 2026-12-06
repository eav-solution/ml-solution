import pandas as pd
from generate_data import generate


def _small():
    return generate(n_aircraft=20, positions_per_aircraft=10, seed=1)


def test_columns_and_label_rate():
    snaps, rem = _small()
    for c in ["snapshot_date", "aircraft_id", "component_serial", "position_id", "temp", "vibration",
              "pressure", "faults_minor", "faults_major", "horizon_end_date", "label", "removal_id"]:
        assert c in snaps.columns
    assert 0.010 <= snaps["label"].mean() <= 0.035   # small sample, wider bounds


def test_snapshots_on_common_two_day_grid():
    snaps, _ = _small()
    dates = pd.Series(sorted(snaps["snapshot_date"].unique()))
    assert (dates.diff().dropna() == pd.Timedelta(days=2)).all()


def test_censored_rows_dropped():               # Review Focus 3
    snaps, _ = _small()
    assert (snaps["horizon_end_date"] <= pd.Timestamp("2025-12-31")).all()


def test_positive_rows_point_to_unscheduled_removal():
    snaps, rem = _small()
    pos = snaps[snaps["label"] == 1]
    unsched = set(rem.loc[rem["removal_type"] == "unscheduled", "removal_id"])
    assert set(pos["removal_id"]) <= unsched
    assert (snaps.loc[snaps["label"] == 0, "removal_id"].isna()).all()


def test_data_quality_issues_injected():
    snaps, _ = _small()
    assert 0.03 <= snaps["temp"].isna().mean() <= 0.20
    assert (snaps["vibration"] < 0).any() or (snaps["vibration"] > 50).any()   # impossible outliers present
    assert snaps.groupby("component_serial").size().min() <= 3                 # new components present
    assert snaps["part_number"].nunique() >= 15
