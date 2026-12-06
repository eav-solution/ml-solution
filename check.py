"""Self-check after train.py: data as expected, no leakage, KPI met. Fails loudly if not."""
import json

import pandas as pd

from features import TEST_START, VAL_START, load_data, split

snaps = load_data()
m = json.load(open("artifacts/metrics.json"))
holdout = set(m["holdout_aircraft"])
train, val, _ = split(snaps, holdout)

# Data: about 2% of snapshots are followed by an unscheduled removal
assert 0.015 <= snaps["label"].mean() <= 0.025, "positive rate ~2%"

# Time leakage: no label window of train / validation reaches into the next period
assert train["horizon_end_date"].max() < pd.Timestamp(VAL_START), "train labels leak into val"
assert val["horizon_end_date"].max() < pd.Timestamp(TEST_START), "val labels leak into test"

# Aircraft / component leakage: no serial of a held-out aircraft appears in training
holdout_serials = set(snaps.loc[snaps["aircraft_id"].isin(holdout), "component_serial"])
assert not set(train["component_serial"]) & holdout_serials, "held-out serials in train"

# KPI on the test period (LightGBM): >= 80% of removals caught, <= 5 alerts per 100 components
t = m["lgbm"]["test"]
assert t["event_recall"] >= 0.80 and t["alert_rate_mean"] <= 0.05, t

print(f"ALL CHECKS PASSED: recall {t['event_recall']:.3f}, alerts/100 {100 * t['alert_rate_mean']:.2f}")
