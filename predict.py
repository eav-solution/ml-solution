"""Score every active component on a date: risk score (0-100), alert, top-3 reasons.

Run: python predict.py [--date YYYY-MM-DD] -> artifacts/predictions.csv
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from features import add_features, apply_prep, load_data, risk_score

# Readable names for the features that most often drive risk; other features show their column name
NAMES = {
    "vibration_dev": "Vibration above type baseline",
    "temp_dev": "Temperature above type baseline",
    "pressure_dev": "Pressure vs type baseline",
    "vibration_trend": "Vibration trend",
    "temp_trend": "Temperature trend",
    "pressure_trend": "Pressure trend",
    "faults_major_30d": "Major fault codes in 30 days",
    "faults_minor_30d": "Minor fault codes in 30 days",
    "cycles_since_shop_visit": "Cycles since shop visit",
    "n_sensors_missing": "Sensors not reporting",
}


def reasons(model, X, k=3):
    """Top-k features pushing risk UP for each row, as text such as 'Vibration trend: 0.48'.
    Uses LightGBM's built-in TreeSHAP (pred_contrib=True): one contribution per feature,
    plus a base value in the last column, which we drop."""
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    fmt = lambda v: "missing" if pd.isna(v) else f"{v:.4g}" if isinstance(v, (int, float)) else str(v)

    out = []
    for i, c in enumerate(contrib):
        top = [j for j in np.argsort(-c)[:k] if c[j] > 0]    # largest positive contributions only
        out.append([f"{NAMES.get(X.columns[j], X.columns[j])}: {fmt(X.iat[i, j])}" for j in top])
    return out


def score(bundle, df):
    """df = rows after add_features(). Returns them with risk_score, alert and reasons, highest risk first."""
    X = apply_prep(df, bundle["prep"])     # same baselines and categories as in training

    out = df.assign(risk_score=risk_score(bundle["model"].predict_proba(X)[:, 1]))
    out["alert"] = out["risk_score"] >= bundle["threshold"]
    out["reasons"] = ["; ".join(r) for r in reasons(bundle["model"], X)]
    return out.sort_values("risk_score", ascending=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", type=pd.Timestamp, help="default: latest date with the full fleet")
    date = ap.parse_args().date

    snaps = load_data()
    n = snaps.groupby("snapshot_date").size()     # active components per scoring date

    # Scoring runs every 2 days: use the latest scoring date on or before the requested day.
    # Without --date, use the latest near-full-fleet date: the synthetic data's last weeks are thin
    # because rows whose 30-cycle label was not yet known were dropped.
    days = n.index[n.index <= date] if date is not None else n.index[n >= 0.9 * n.median()]
    if days.empty:
        ap.error(f"no snapshots on or before {date.date()}")
    day = days.max()

    # Rolling features need history, so build them from all snapshots up to that day
    active = snaps.loc[snaps["snapshot_date"] == day, "component_serial"]
    feats = add_features(snaps[(snaps["snapshot_date"] <= day) & snaps["component_serial"].isin(active)])
    out = score(joblib.load("artifacts/model_lgbm.joblib"), feats[feats["snapshot_date"] == day])

    cols = ["position_id", "component_serial", "component_type", "risk_score", "alert", "reasons"]
    out[cols].to_csv("artifacts/predictions.csv", index=False)
    print(f"{day.date()}: {len(out)} active components, {out['alert'].sum()} alerts")
    print(out[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
