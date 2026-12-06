"""Risk score for every active component + reasons.

Run:
  python predict.py                    # score the latest near-full-fleet date -> artifacts/predictions.csv
  python predict.py --date 2025-12-01  # score the latest scoring date on/before that day (every 2 days)
  python predict.py --examples         # 5 examples (3 TP, 1 FP, 1 FN) from the test set -> artifacts/examples.md
"""
import argparse
import sys

import joblib
import numpy as np
import pandas as pd

from features import SENSORS, add_features, apply_baselines, apply_category_maps, clean, load_data, to_risk_score

# Turn feature names into plain sentences for maintenance engineers
REASON_TEMPLATES = {
    "vibration": "Vibration reading {value:.2f}",
    "vibration_mean5": "Average vibration over last 5 snapshots {value:.2f}",
    "vibration_slope5": "Vibration trending {trend} ({value:+.3f} per snapshot)",
    "temp": "Temperature reading {value:.1f} °C",
    "temp_mean5": "Average temperature over last 5 snapshots {value:.1f} °C",
    "temp_slope5": "Temperature trending {trend} ({value:+.2f} °C per snapshot)",
    "pressure": "Pressure reading {value:.0f}",
    "pressure_mean5": "Average pressure over last 5 snapshots {value:.0f}",
    "pressure_slope5": "Pressure trending {trend} ({value:+.1f} per snapshot)",
    "faults_major_30d": "{value:.0f} major fault code(s) in last 30 days",
    "faults_minor_30d": "{value:.0f} minor fault code(s) in last 30 days",
    "faults_major_90d": "{value:.0f} major fault code(s) in last 90 days",
    "faults_minor_90d": "{value:.0f} minor fault code(s) in last 90 days",
    "days_since_last_fault": "Last fault code {value:.0f} day(s) ago",
    "cycles_since_shop_visit": "{value:.0f} cycles since last shop visit",
    "cycles_since_install": "{value:.0f} cycles since installation",
    "prior_removals": "Unit has been removed {value:.0f} time(s) before",
    "position_prior_unsched_removals": "{value:.0f} earlier unscheduled removal(s) at this position",
    "n_sensors_missing": "{value:.0f} sensor(s) not reporting",
    "is_new_component": "Recently installed component",
    "days_since_last_check": "{value:.0f} days since last A-check",
    "aircraft_age_years": "Aircraft age {value:.1f} years",
    "avg_cycles_per_day": "Aircraft flies {value:.1f} cycles/day",
    "part_number": "Part number {value}",
    "manufacturer": "Manufacturer {value}",
    "climate_zone": "Operates in {value} climate",
    "component_type": "Component type {value}",
    "aircraft_type": "Aircraft type {value}",
    "operator": "Operator {value}",
}


DEV_TEMPLATES = {"vibration": "Vibration {value:.2f} {direction} the fleet baseline for this component type",
                 "temp": "Temperature {value:.1f} °C {direction} the fleet baseline",
                 "pressure": "Pressure {value:.0f} {direction} the fleet baseline"}


def _reason(feature: str, value) -> str:
    base = feature.split("_")[0]
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        # A missing value means different things per feature family
        if base in SENSORS and feature.endswith(("_slope5", "_mean5")):
            return f"Not enough recent {base} readings to see a trend"
        if base in SENSORS:
            return f"{base.capitalize() if base != 'temp' else 'Temperature'} sensor not reporting (missing data)"
        if feature == "days_since_last_fault":
            return "No fault codes recorded on this unit"
        return f"{feature} not available"
    if feature == "history_length":
        return (f"Only {value:.0f} snapshot(s) of history (recently installed)" if value < 5
                else f"{value:.0f} snapshots of history on this unit")
    if base in SENSORS and feature.endswith("_dev"):
        return DEV_TEMPLATES[base].format(value=abs(value), direction="above" if value >= 0 else "below")
    tpl = REASON_TEMPLATES.get(feature, "{feature} = {value}")
    trend = "up" if isinstance(value, (int, float, np.number)) and value >= 0 else "down"
    return tpl.format(feature=feature, value=value, trend=trend)


def _prepare(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Apply exactly the steps fitted at training time (sensor baselines, category groups)."""
    X = apply_category_maps(apply_baselines(df, bundle["baselines"]), bundle["category_maps"])
    return X[bundle["numeric_features"] + bundle["categoricals"]]


def explain(bundle: dict, X: pd.DataFrame, top_k: int = 3) -> list[list[str]]:
    """Top_k features pushing risk UP the most (largest positive SHAP) for each row.
    SHAP comes from LightGBM's built-in TreeSHAP (pred_contrib=True)."""
    contrib = bundle["model"].predict(X, pred_contrib=True)[:, :-1]     # last column = base value
    cols = X.columns
    out = []
    for i in range(len(X)):
        order = np.argsort(-contrib[i])
        reasons = [_reason(cols[j], X.iloc[i, j]) for j in order[:top_k] if contrib[i, j] > 0]
        out.append(reasons or ["No strong risk drivers"])
    return out


def score(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """df after clean() + add_features(). Returns df + risk_score (0-100), alert, reason_1..3."""
    X = _prepare(bundle, df)
    p = bundle["model"].predict_proba(X)[:, 1]
    out = df.copy()
    out["risk_score"] = to_risk_score(p)
    out["alert"] = out["risk_score"] >= bundle["threshold"]     # threshold on the 0-100 scale
    reasons = explain(bundle, X)
    for k in range(3):
        out[f"reason_{k + 1}"] = [r[k] if len(r) > k else "" for r in reasons]
    return out


def score_date(bundle: dict, date=None) -> pd.DataFrame:
    snaps, removals = load_data()
    counts = snaps.groupby("snapshot_date").size()
    if date is None:
        # Default: latest date with a near-full fleet. The last weeks of data are thin because snapshots
        # without a complete 30-cycle label window were dropped at generation (not an issue in production).
        date = counts[counts >= 0.9 * counts.median()].index.max()
    else:
        try:
            asked = pd.Timestamp(date)
        except ValueError:
            print(f"Invalid date '{date}': use YYYY-MM-DD", file=sys.stderr)
            sys.exit(1)
        # Scoring runs every 2 days -> take the latest scoring date ON OR BEFORE the requested day
        earlier = counts.index[counts.index <= asked]
        if earlier.empty:
            print(f"No snapshots on or before {asked.date()} (data covers {counts.index.min().date()} "
                  f"to {counts.index.max().date()})", file=sys.stderr)
            sys.exit(1)
        date = earlier.max()
    date = pd.Timestamp(date)
    active = snaps.loc[snaps["snapshot_date"] == date, "component_serial"]
    # Features need history -> take all snapshots UP TO that day for the active components
    hist = snaps[(snaps["snapshot_date"] <= date) & snaps["component_serial"].isin(active)]
    feats = add_features(clean(hist), removals[removals["removal_date"] < date])
    return score(bundle, feats[feats["snapshot_date"] == date]).sort_values("risk_score", ascending=False)


KEY_COLS = ["component_type", "part_number", "manufacturer", "aircraft_id", "cycles_since_shop_visit",
            "vibration", "vibration_dev", "vibration_slope5", "temp_dev", "faults_major_30d",
            "faults_minor_30d", "n_sensors_missing"]


def write_examples(bundle: dict, path: str = "artifacts/examples.md") -> None:
    t = pd.read_csv("artifacts/test_scored.csv", parse_dates=["snapshot_date"])
    thr = bundle["threshold"]
    alert = t["score_lgbm"] >= thr
    tp = t[alert & (t["label"] == 1)].sort_values("score_lgbm", ascending=False).drop_duplicates("removal_id").head(3)
    fp = t[alert & (t["label"] == 0)].sort_values("score_lgbm", ascending=False).head(1)
    caught = t.loc[alert & (t["label"] == 1), "removal_id"].unique()
    fn = (t[(t["label"] == 1) & ~t["removal_id"].isin(caught)]
          .sort_values("score_lgbm", ascending=False).head(1))
    picks = [(r, "True positive — removal caught") for _, r in tp.iterrows()]
    picks += [(r, "False positive — alert, but no removal within 30 cycles") for _, r in fp.iterrows()]
    picks += [(r, "False negative — removal missed (highest-scoring snapshot of that event)") for _, r in fn.iterrows()]

    rows = pd.DataFrame([r for r, _ in picks])
    scored = score(bundle, rows)
    lines = ["# Example predictions (test period, LightGBM)", "",
             f"Alert threshold: risk score >= {thr:.1f}", ""]
    for i, ((r, kind), (_, s)) in enumerate(zip(picks, scored.iterrows()), 1):
        lines += [f"## Example {i}: {kind}", "",
                  f"- Component `{r['component_serial']}` at position `{r['position_id']}`, "
                  f"snapshot {r['snapshot_date'].date()}",
                  f"- Risk score **{s['risk_score']}** (alert: {'yes' if s['alert'] else 'no'}); "
                  f"actual outcome: {'unscheduled removal within 30 cycles' if r['label'] == 1 else 'no removal'}",
                  "- Top reasons (SHAP):"]
        lines += [f"  {k}. {s[f'reason_{k}']}" for k in (1, 2, 3) if s[f"reason_{k}"]]
        lines += ["", "| " + " | ".join(KEY_COLS) + " |", "|" + "---|" * len(KEY_COLS),
                  "| " + " | ".join(f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c]) for c in KEY_COLS) + " |", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {len(picks)} examples to {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="scoring date YYYY-MM-DD (default: latest date with the full fleet)")
    ap.add_argument("--examples", action="store_true", help="write 5 explained test examples")
    args = ap.parse_args(argv)
    bundle = joblib.load("artifacts/model_lgbm.joblib")
    if args.examples:
        write_examples(bundle)
        return
    out = score_date(bundle, args.date)
    keep = ["snapshot_date", "aircraft_id", "position_id", "component_serial", "component_type",
            "part_number", "risk_score", "alert", "reason_1", "reason_2", "reason_3"]
    out[keep].to_csv("artifacts/predictions.csv", index=False)
    n_alert = int(out["alert"].sum())
    print(f"{out['snapshot_date'].iloc[0].date()}: {len(out)} active components, {n_alert} alerts "
          f"({100 * n_alert / len(out):.1f} per 100). Top 10:")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(out[keep[2:]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
