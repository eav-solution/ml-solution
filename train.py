"""Train Logistic Regression vs LightGBM, choose the alert threshold on validation, evaluate on test.
Run: python train.py -> artifacts/ (models, metrics.json, examples.md)"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICALS, FEATURES, add_features, apply_prep, fit_prep, load_data, risk_score, split
from predict import reasons

MAX_ALERT_RATE, MIN_RECALL = 0.05, 0.80        # KPI: <= 5 alerts / 100 components, >= 80% removals caught
COST_MISS, COST_FALSE_ALARM = 50_000, 1_500    # assumed USD: missed removal (AOG) vs false alarm


def kpi(df, score, thr, seg=None):
    """Alert rate per scoring date; recall per removal event (>= 1 alert in its 30-cycle window).
    Worst day = max over near-full-fleet dates (the last dates are censored down to a few components).
    seg (row mask): rates on those rows; recall for events with >= 1 row in it, an alert on any snapshot counts."""
    alert = pd.Series(np.asarray(score) >= thr, index=df.index)
    pos = df["label"] == 1
    caught = alert[pos].groupby(df.loc[pos, "removal_id"]).any()
    if seg is not None:
        caught = caught.loc[df.loc[pos & seg, "removal_id"].unique()]
        df, alert, pos = df[seg], alert[seg], pos[seg]
    by_date = alert.groupby(df["snapshot_date"])
    rate, n = by_date.mean(), by_date.size()
    return {"event_recall": caught.mean(), "alert_rate_mean": rate.mean(),
            "alert_rate_max": rate[n >= 0.9 * n.median()].max(),
            "precision": pos[alert].mean(), "missed": int((~caught).sum()), "false_alarms": int((alert & ~pos).sum())}


def choose_threshold(df, score):
    """Cheapest threshold (misses x $50k + false alarms x $1.5k) meeting both KPI limits.
    If recall >= 80% is impossible within budget, the budget wins (lowest threshold within it)."""
    rows = [(t, kpi(df, score, t)) for t in np.unique(score)]
    within = [(t, k) for t, k in rows if k["alert_rate_mean"] <= MAX_ALERT_RATE + 1e-9]
    good = [(t, k) for t, k in within if k["event_recall"] >= MIN_RECALL]
    if not good:
        return float(within[0][0])
    return float(min(good, key=lambda r: r[1]["missed"] * COST_MISS + r[1]["false_alarms"] * COST_FALSE_ALARM)[0])


def psi(ref, cur, bins=10):
    """Population Stability Index (drift): < 0.1 stable, > 0.2 investigate."""
    ref, cur = pd.Series(ref).dropna(), pd.Series(cur).dropna()
    edges = np.unique(ref.quantile(np.linspace(0, 1, bins + 1)[1:-1]))
    r, c = (np.bincount(np.digitize(x, edges), minlength=len(edges) + 1) / len(x) + 1e-6 for x in (ref, cur))
    return float(np.sum((c - r) * np.log(c / r)))


def main():
    # Data and leakage-safe split: 15% of aircraft never seen in training
    df = add_features(load_data())
    ids = sorted(df["aircraft_id"].unique())
    holdout = set(np.random.default_rng(42).choice(ids, round(0.15 * len(ids)), replace=False))
    train, val, test = split(df, holdout)
    prep = fit_prep(train)
    X_tr, X_va, X_te = (apply_prep(x, prep) for x in (train, val, test))
    y_tr, y_va = train["label"], val["label"]

    # Model 1: Logistic Regression (impute + scale + one-hot, balanced class weights)
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    lr = make_pipeline(
        ColumnTransformer([("num", numeric, FEATURES), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICALS)]),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)).fit(X_tr, y_tr)

    # Model 2: LightGBM (native NaN + categoricals, class weight neg/pos, early stopping on validation)
    lgbm = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, scale_pos_weight=(y_tr == 0).sum() / y_tr.sum(),
                              metric="average_precision", random_state=42, verbose=-1)
    lgbm.fit(X_tr, y_tr, eval_X=(X_va,), eval_y=(y_va,), callbacks=[lgb.early_stopping(50, verbose=False)])

    # Threshold chosen on validation, frozen, then evaluated on test
    Path("artifacts").mkdir(exist_ok=True)
    m, s = {}, {}
    for name, model in (("lr", lr), ("lgbm", lgbm)):
        p_te = model.predict_proba(X_te)[:, 1]
        s_va, s[name] = risk_score(model.predict_proba(X_va)[:, 1]), risk_score(p_te)
        thr = choose_threshold(val, s_va)
        m[name] = {"threshold": thr, "pr_auc_test": average_precision_score(test["label"], p_te),
                   "roc_auc_test": roc_auc_score(test["label"], p_te),
                   "val": kpi(val, s_va, thr), "test": kpi(test, s[name], thr)}
        joblib.dump({"model": model, "prep": prep, "threshold": thr}, f"artifacts/model_{name}.joblib")

    # Hard segments and drift (LightGBM). Pumps by month carry the injected sensor drift.
    st, thr = s["lgbm"], m["lgbm"]["threshold"]
    month = test["snapshot_date"].dt.strftime("%Y-%m")
    months = sorted(month.unique())
    segs = {"unseen_aircraft": test["aircraft_id"].isin(holdout), "new_components": test["is_new_component"] == 1,
            "sensor_missing": test["n_sensors_missing"] > 0,
            **{f"pump_{mo}": (test["component_type"] == "pump") & (month == mo) for mo in months}}
    m["segments"] = {k: kpi(test, st, thr, v) for k, v in segs.items()}
    m["psi_temp_by_month"] = {mo: psi(X_tr["temp"], X_te.loc[month == mo, "temp"]) for mo in months}
    m["holdout_aircraft"] = sorted(holdout)
    Path("artifacts/metrics.json").write_text(json.dumps(m, indent=2, default=lambda o: o.item()))

    write_examples(test.assign(score=st), X_te, thr, lgbm)
    print(pd.DataFrame({k: {"threshold": m[k]["threshold"], "pr_auc": m[k]["pr_auc_test"], **m[k]["test"]}
                        for k in ("lr", "lgbm")}).round(3))


def write_examples(t, X, thr, model):
    """3 true positives, 1 false positive, 1 false negative (test), each with its top-3 reasons."""
    alert, pos = t["score"] >= thr, t["label"] == 1
    picks = [("True positive", t[alert & pos].sort_values("score", ascending=False).drop_duplicates("removal_id")[:3]),
             ("False positive", t[alert & ~pos].nlargest(1, "score")),
             ("False negative", t[pos & ~t["removal_id"].isin(t.loc[alert & pos, "removal_id"])].nlargest(1, "score"))]
    lines = [f"# Example predictions (test, LightGBM, alert at risk score >= {thr})"]
    for kind, rows in picks:
        for (_, r), why in zip(rows.iterrows(), reasons(model, X.loc[rows.index])):
            lines += [f"\n## {kind}: {r['component_type']} {r['part_number']}, {r['position_id']}, "
                      f"{r['snapshot_date'].date()}, risk {r['score']}", *[f"- {w}" for w in why]]
    Path("artifacts/examples.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
