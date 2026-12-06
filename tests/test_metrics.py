import numpy as np
import pandas as pd
from train import _kpi_scanner, choose_threshold, psi


def _df():
    # 2 ngày × 10 linh kiện; event R1 có 2 dòng dương, R2 có 1 dòng dương
    d = pd.DataFrame({"snapshot_date": np.repeat(pd.to_datetime(["2025-07-01", "2025-07-03"]), 10),
                      "component_serial": [f"S{i}" for i in range(10)] * 2,
                      "label": 0, "removal_id": pd.Series([None] * 20, dtype=object)})
    d.loc[[0, 10], "label"] = 1
    d.loc[[0, 10], "removal_id"] = "R1"
    d.loc[[5], "label"] = 1
    d.loc[[5], "removal_id"] = "R2"
    return d


def test_event_recall_counts_events_not_rows():
    d = _df(); s = np.zeros(len(d)); s[10] = 0.9           # chỉ bắt được 1 trong 2 dòng của R1
    r = _kpi_scanner(d, s)(0.5)
    assert r["event_recall"] == 0.5                         # R1 bắt được, R2 bỏ sót
    assert abs(r["row_recall"] - 1 / 3) < 1e-9


def test_alert_rate_per_date():
    d = _df(); s = np.zeros(len(d)); s[[0, 1]] = 0.9      # ngày 1: 2/10 alert, ngày 2: 0/10
    r = _kpi_scanner(d, s)(0.5)
    assert r["alert_rate_max"] == 0.2 and abs(r["alert_rate_mean"] - 0.1) < 1e-9


def test_threshold_uses_ge_and_respects_budget():      # Review Focus 4
    d = _df(); s = np.zeros(len(d)); s[[0, 5, 10]] = 0.7
    thr, info = choose_threshold(d, s, max_alert_rate=0.15, min_recall=0.8)
    assert thr == 0.7                                      # score == thr vẫn được tính là alert
    assert info["event_recall"] == 1.0 and info["alert_rate_mean"] <= 0.15 + 1e-9 and info["met_kpi"]


def test_threshold_falls_back_to_budget_when_kpi_infeasible():
    d = _df(); s = np.linspace(0, 1, len(d))               # score không liên quan đến nhãn
    thr, info = choose_threshold(d, s, max_alert_rate=0.05, min_recall=0.8)
    assert info["alert_rate_mean"] <= 0.05 and not info["met_kpi"]


def test_psi():
    rng = np.random.default_rng(0); a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, rng.normal(1.0, size=5000)) > 0.2


def test_threshold_minimises_mro_cost_within_budget():
    # 5 sự kiện trên 50 linh kiện. thr=0.9 bắt 4/5 (đủ 80%), thr=0.6 bắt 5/5 nhưng thêm 1 báo động giả.
    # Bỏ sót 1 lần tháo ($50k) đắt hơn nhiều 1 báo động giả ($1.5k) -> phải chọn 0.6.
    d = pd.DataFrame({"snapshot_date": pd.Timestamp("2025-07-01"),
                      "component_serial": [f"S{i}" for i in range(50)], "label": 0,
                      "removal_id": pd.Series([None] * 50, dtype=object)})
    d.loc[:4, "label"] = 1
    d.loc[:4, "removal_id"] = ["R1", "R2", "R3", "R4", "R5"]
    s = np.zeros(50); s[:4] = 0.9; s[4] = 0.6; s[10] = 0.6
    thr, info = choose_threshold(d, s, max_alert_rate=0.2, min_recall=0.8)
    assert thr == 0.6 and info["event_recall"] == 1.0
