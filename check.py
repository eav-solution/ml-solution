"""Self-check after train.py: no leakage, KPI met."""
import json

import pandas as pd

from features import TEST_START, VAL_START, load_data, split

snaps = load_data()
m = json.load(open("artifacts/metrics.json"))
holdout = set(m["holdout_aircraft"])
train, val, _ = split(snaps, holdout)

assert 0.015 <= snaps["label"].mean() <= 0.025, "positive rate ~2%"
assert train["horizon_end_date"].max() < pd.Timestamp(VAL_START), "train labels leak into val"
assert val["horizon_end_date"].max() < pd.Timestamp(TEST_START), "val labels leak into test"
assert not set(train["component_serial"]) & set(snaps.loc[snaps["aircraft_id"].isin(holdout), "component_serial"])
t = m["lgbm"]["test"]
assert t["event_recall"] >= 0.80 and t["alert_rate_mean"] <= 0.05, t
print(f"ALL CHECKS PASSED: recall {t['event_recall']:.3f}, alerts/100 {100 * t['alert_rate_mean']:.2f}")
