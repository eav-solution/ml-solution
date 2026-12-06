"""Score active components on a date: risk score, alert, top-3 reasons.
Run: python predict.py [--date YYYY-MM-DD] -> artifacts/predictions.csv"""
import argparse

import joblib
import numpy as np
import pandas as pd

from features import add_features, apply_prep, load_data, risk_score

NAMES = {"vibration_dev": "Vibration above type baseline", "temp_dev": "Temperature above type baseline",
         "vibration_trend": "Vibration trend", "temp_trend": "Temperature trend",
         "faults_major_30d": "Major faults in 30 days", "cycles_since_shop_visit": "Cycles since shop visit"}


def reasons(model, X, k=3):
    """Top-k features pushing risk up (LightGBM TreeSHAP; last column is the base value)."""
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    fmt = lambda v: "missing" if pd.isna(v) else f"{v:.4g}" if isinstance(v, (int, float)) else str(v)
    return [[f"{NAMES.get(X.columns[j], X.columns[j])}: {fmt(X.iat[i, j])}" for j in np.argsort(-c)[:k] if c[j] > 0]
            for i, c in enumerate(contrib)]


def score(bundle, df):
    X = apply_prep(df, bundle["prep"])
    out = df.assign(risk_score=risk_score(bundle["model"].predict_proba(X)[:, 1]))
    out["alert"] = out["risk_score"] >= bundle["threshold"]
    out["reasons"] = ["; ".join(r) for r in reasons(bundle["model"], X)]
    return out.sort_values("risk_score", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=pd.Timestamp)
    date = ap.parse_args().date
    snaps = load_data()
    n = snaps.groupby("snapshot_date").size()
    # Latest scoring date on/before --date; default = latest near-full-fleet date (data end is censored)
    days = n.index[n.index <= date] if date is not None else n.index[n >= 0.9 * n.median()]
    if days.empty:
        ap.error("no snapshots on or before that date")
    day = days.max()
    active = snaps.loc[snaps["snapshot_date"] == day, "component_serial"]
    feats = add_features(snaps[(snaps["snapshot_date"] <= day) & snaps["component_serial"].isin(active)])
    out = score(joblib.load("artifacts/model_lgbm.joblib"), feats[feats["snapshot_date"] == day])
    cols = ["position_id", "component_serial", "component_type", "risk_score", "alert", "reasons"]
    out[cols].to_csv("artifacts/predictions.csv", index=False)
    print(f"{day.date()}: {len(out)} components, {out['alert'].sum()} alerts\n{out[cols].head(10).to_string(index=False)}")


if __name__ == "__main__":
    main()
