"""Self-check cuối cùng: không leak + KPI đạt. Chạy sau train.py:  python check.py"""
import json

import pandas as pd

from features import TEST_START, TRAIN_END, VAL_START, load_data, split

snaps, _ = load_data()
m = json.load(open("artifacts/metrics.json"))
holdout = set(m["split"]["holdout_aircraft"])

# 1) Tỷ lệ dương ~2%
rate = snaps["label"].mean()
assert 0.015 <= rate <= 0.025, f"positive rate {rate:.4f}"

# 2) Không leak theo thời gian: cửa sổ nhãn của train/val không tràn sang kỳ sau
train, val, test = split(snaps, holdout)
assert train["horizon_end_date"].max() < pd.Timestamp(VAL_START)
assert val["horizon_end_date"].max() < pd.Timestamp(TEST_START)
assert train["snapshot_date"].max() <= pd.Timestamp(TRAIN_END)

# 3) Không leak theo tàu bay / linh kiện
assert not set(train["aircraft_id"]) & holdout
holdout_serials = set(snaps.loc[snaps["aircraft_id"].isin(holdout), "component_serial"])
assert not set(train["component_serial"]) & holdout_serials

# 4) KPI trên test (LightGBM)
t = m["lgbm"]["test"]
assert t["event_recall"] >= 0.80, f"event recall {t['event_recall']}"
assert t["alert_rate_mean"] <= 0.05, f"alert rate {t['alert_rate_mean']}"

print(f"positive rate {rate:.4f} | test event recall {t['event_recall']:.3f} | "
      f"alerts/100 {100 * t['alert_rate_mean']:.2f} (max {100 * t['alert_rate_max']:.2f})")
print("ALL CHECKS PASSED")
