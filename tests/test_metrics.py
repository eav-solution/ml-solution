import numpy as np
import pandas as pd
from train import _kpi_scanner, choose_threshold, psi


def _df():
    # 2 days x 10 components; event R1 has 2 positive rows, R2 has 1
    d = pd.DataFrame({"snapshot_date": np.repeat(pd.to_datetime(["2025-07-01", "2025-07-03"]), 10),
                      "component_serial": [f"S{i}" for i in range(10)] * 2,
                      "label": 0, "removal_id": pd.Series([None] * 20, dtype=object)})
    d.loc[[0, 10], "label"] = 1
    d.loc[[0, 10], "removal_id"] = "R1"
    d.loc[[5], "label"] = 1
    d.loc[[5], "removal_id"] = "R2"
    return d


def test_event_recall_counts_events_not_rows():
    d = _df(); s = np.zeros(len(d)); s[10] = 0.9           # catches only 1 of R1's 2 rows
    r = _kpi_scanner(d, s)(0.5)
    assert r["event_recall"] == 0.5                         # R1 caught, R2 missed
    assert abs(r["row_recall"] - 1 / 3) < 1e-9


def test_alert_rate_per_date():
    d = _df(); s = np.zeros(len(d)); s[[0, 1]] = 0.9      # day 1: 2/10 alerts, day 2: 0/10
    r = _kpi_scanner(d, s)(0.5)
    assert r["alert_rate_max"] == 0.2 and abs(r["alert_rate_mean"] - 0.1) < 1e-9


def test_threshold_uses_ge_and_respects_budget():      # Review Focus 4
    d = _df(); s = np.zeros(len(d)); s[[0, 5, 10]] = 0.7
    thr, info = choose_threshold(d, s, max_alert_rate=0.15, min_recall=0.8)
    assert thr == 0.7                                      # score == thr still counts as an alert
    assert info["event_recall"] == 1.0 and info["alert_rate_mean"] <= 0.15 + 1e-9 and info["met_kpi"]


def test_threshold_falls_back_to_budget_when_kpi_infeasible():
    d = _df(); s = np.linspace(0, 1, len(d))               # score unrelated to the label
    thr, info = choose_threshold(d, s, max_alert_rate=0.05, min_recall=0.8)
    assert info["alert_rate_mean"] <= 0.05 and not info["met_kpi"]


def test_psi():
    rng = np.random.default_rng(0); a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, rng.normal(1.0, size=5000)) > 0.2


def test_threshold_minimises_mro_cost_within_budget():
    # 5 events on 50 components. thr=0.9 catches 4/5 (meets 80%), thr=0.6 catches 5/5 but adds 1 false alarm.
    # A missed removal ($50k) costs far more than a false alarm ($1.5k) -> must pick 0.6.
    d = pd.DataFrame({"snapshot_date": pd.Timestamp("2025-07-01"),
                      "component_serial": [f"S{i}" for i in range(50)], "label": 0,
                      "removal_id": pd.Series([None] * 50, dtype=object)})
    d.loc[:4, "label"] = 1
    d.loc[:4, "removal_id"] = ["R1", "R2", "R3", "R4", "R5"]
    s = np.zeros(50); s[:4] = 0.9; s[4] = 0.6; s[10] = 0.6
    thr, info = choose_threshold(d, s, max_alert_rate=0.2, min_recall=0.8)
    assert thr == 0.6 and info["event_recall"] == 1.0
