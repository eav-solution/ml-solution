import subprocess
import sys

import joblib
import numpy as np
from features import load_data, clean, add_features
from predict import score


def _rows():
    snaps, rem = load_data()
    df = add_features(clean(snaps), rem)
    return df[df["snapshot_date"] == df["snapshot_date"].max()].head(50).copy()


def test_new_component_all_sensors_missing_still_scored():   # Review Focus 2
    bundle = joblib.load("artifacts/model_lgbm.joblib")
    df = _rows()
    df.loc[df.index[0], ["temp", "vibration", "pressure"]] = np.nan
    df.loc[df.index[0], ["history_length", "is_new_component"]] = [0, 1]
    df.loc[df.index[1], "part_number"] = "NEVER_SEEN_PN"         # Review Focus 1
    out = score(bundle, df)
    assert out["risk_score"].between(0, 100).all()
    assert out["risk_score"].notna().all()
    assert out["reason_1"].notna().all()


def test_bad_date_exits_nonzero():                              # Review Focus 5
    r = subprocess.run([sys.executable, "predict.py", "--date", "1999-01-01"], capture_output=True, text=True)
    assert r.returncode != 0 and "No snapshots" in r.stderr


def test_reason_text_by_feature_family():
    from predict import _reason
    assert "history" in _reason("history_length", 143.0) and "Only" not in _reason("history_length", 143.0)
    assert _reason("history_length", 2.0).startswith("Only 2")
    assert _reason("vibration_slope5", float("nan")) == "Not enough recent vibration readings to see a trend"
    assert _reason("vibration_dev", float("nan")) == "Vibration sensor not reporting (missing data)"
    assert _reason("days_since_last_fault", float("nan")) == "No fault codes recorded on this unit"
    assert "below" in _reason("vibration_dev", -0.5) and "-" not in _reason("vibration_dev", -0.5)


def test_lr_model_loads_outside_train():
    r = subprocess.run([sys.executable, "-c", "import joblib; joblib.load('artifacts/model_lr.joblib')"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-300:]


def test_date_between_scoring_days_snaps_back():
    r = subprocess.run([sys.executable, "predict.py", "--date", "2025-12-01"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-300:]
    assert r.stdout.startswith("2025-11-30")


def test_invalid_date_clear_error():
    r = subprocess.run([sys.executable, "predict.py", "--date", "not-a-date"], capture_output=True, text=True)
    assert r.returncode != 0 and "Invalid date" in r.stderr and "Traceback" not in r.stderr


def test_displayed_score_consistent_with_alert():
    from predict import to_risk_score
    assert to_risk_score(np.array([0.92758]))[0] == 92.7      # truncated, not rounded up to 92.8
    bundle = joblib.load("artifacts/model_lgbm.joblib")
    out = score(bundle, _rows())
    assert (out["alert"] == (out["risk_score"] >= bundle["threshold"])).all()
    assert bundle["threshold"] == round(bundle["threshold"], 1)   # threshold on the risk-score scale
