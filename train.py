"""Train Logistic Regression and LightGBM, pick the alert threshold on validation, evaluate on test.

Run: python train.py -> artifacts/ (models, metrics.json, examples.md), figures/
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICALS, FEATURES, add_features, apply_prep, fit_prep, load_data, risk_score, split
from predict import reasons

# Business KPI: catch >= 80% of removals with <= 5 alerts per 100 active components per scoring run
MAX_ALERT_RATE, MIN_RECALL = 0.05, 0.80

# Assumed cost in USD, used to choose between thresholds that both meet the KPI.
# A missed removal means AOG / delay / unplanned logistics; a false alarm means troubleshooting time.
COST_MISS, COST_FALSE_ALARM = 50_000, 1_500


def kpi(df, score, thr):
    """MRO metrics at one threshold.
    - alert rate: share of active components alerted on each scoring date (the KPI budget)
    - event recall: share of removals with at least one alert in the 30 cycles before (the KPI target)"""
    alert = pd.Series(np.asarray(score) >= thr, index=df.index)
    pos = df["label"] == 1

    rate = alert.groupby(df["snapshot_date"]).mean()                    # per scoring date
    caught = alert[pos].groupby(df.loc[pos, "removal_id"]).any()        # per removal event

    return {
        "event_recall": caught.mean(),
        "alert_rate_mean": rate.mean(),
        "alert_rate_max": rate.max(),
        "precision": pos[alert].mean(),               # share of alerts followed by a removal
        "missed": int((~caught).sum()),
        "false_alarms": int((alert & ~pos).sum()),
    }


def choose_threshold(df, score):
    """Pick the alert threshold (run on VALIDATION only, then frozen for test).
    1. keep thresholds within the alert budget that reach the recall target;
    2. among them take the cheapest (missed removals x $50k + false alarms x $1.5k);
    3. if none reaches the target, the budget wins: lowest threshold within budget = best possible recall."""
    rows = [(t, kpi(df, score, t)) for t in np.unique(score)]
    within = [(t, k) for t, k in rows if k["alert_rate_mean"] <= MAX_ALERT_RATE + 1e-9]   # 1e-9: float rounding
    good = [(t, k) for t, k in within if k["event_recall"] >= MIN_RECALL]

    if not good:
        return float(within[0][0])

    cost = lambda r: r[1]["missed"] * COST_MISS + r[1]["false_alarms"] * COST_FALSE_ALARM
    return float(min(good, key=cost)[0])


def psi(ref, cur, bins=10):
    """Population Stability Index, a drift measure: < 0.1 stable, 0.1-0.2 watch, > 0.2 drift.
    Bins are deciles of the reference (training) data; PSI compares the share of rows per bin."""
    ref, cur = pd.Series(ref).dropna(), pd.Series(cur).dropna()
    edges = np.unique(ref.quantile(np.linspace(0, 1, bins + 1)[1:-1]))
    r, c = (np.bincount(np.digitize(x, edges), minlength=len(edges) + 1) / len(x) + 1e-6 for x in (ref, cur))
    return float(np.sum((c - r) * np.log(c / r)))


def main():
    Path("artifacts").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    # --- 1. Data, features, split -------------------------------------------------------------
    df = add_features(load_data())

    # Hold out 15% of aircraft from training to test generalisation to unseen tails
    ids = sorted(df["aircraft_id"].unique())
    holdout = set(np.random.default_rng(42).choice(ids, round(0.15 * len(ids)), replace=False))
    train, val, test = split(df, holdout)

    # Baselines and category lists are fitted on train only, then applied to all three sets
    prep = fit_prep(train)
    X_tr, X_va, X_te = (apply_prep(x, prep) for x in (train, val, test))
    y_tr, y_va = train["label"], val["label"]

    # --- 2. Two models --------------------------------------------------------------------------
    # Logistic Regression: one weight per feature, easy to explain. Needs missing values filled
    # (median + a *_missing indicator column), scaled numbers and one-hot categories.
    # class_weight="balanced" makes the rare positives (2%) count as much as the negatives.
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    lr = Pipeline([
        ("prep", ColumnTransformer([("num", numeric, FEATURES),
                                    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICALS)])),
        ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)),
    ]).fit(X_tr, y_tr)

    # LightGBM: boosted trees, handles NaN and categoricals natively and captures interactions.
    # scale_pos_weight = negatives / positives balances the classes; early stopping on validation
    # PR-AUC stops adding trees once they no longer help.
    lgbm = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, scale_pos_weight=(y_tr == 0).sum() / y_tr.sum(),
                              metric="average_precision", random_state=42, verbose=-1)
    lgbm.fit(X_tr, y_tr, eval_X=(X_va,), eval_y=(y_va,), callbacks=[lgb.early_stopping(50, verbose=False)])

    # --- 3. Threshold on validation, evaluation on test -----------------------------------------
    metrics, scores = {}, {}
    for name, model in (("lr", lr), ("lgbm", lgbm)):
        p_va, p_te = model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]
        s_va, s_te = risk_score(p_va), risk_score(p_te)
        thr = choose_threshold(val, s_va)
        scores[name] = (s_va, s_te, p_te)

        metrics[name] = {
            "threshold": thr,
            "pr_auc_test": average_precision_score(test["label"], p_te),   # main threshold-free metric
            "roc_auc_test": roc_auc_score(test["label"], p_te),
            "val": kpi(val, s_va, thr),
            "test": kpi(test, s_te, thr),
        }
        # The saved bundle holds everything needed to score new data exactly as in training
        joblib.dump({"model": model, "prep": prep, "threshold": thr}, f"artifacts/model_{name}.joblib")

    # --- 4. Robustness and drift (LightGBM, the selected model) ---------------------------------
    s_va, s_te, _ = scores["lgbm"]
    thr = metrics["lgbm"]["threshold"]

    # Segments where the model is likely to struggle
    segments = {
        "unseen_aircraft": test["aircraft_id"].isin(holdout),
        "new_components": test["is_new_component"] == 1,
        "sensor_missing": test["n_sensors_missing"] > 0,
    }
    metrics["segments"] = {k: kpi(test[m], s_te[m.to_numpy()], thr) for k, m in segments.items()}

    # Pumps month by month: the injected sensor drift hits pumps, so this shows its cost
    month = test["snapshot_date"].dt.strftime("%Y-%m")
    pump = test["component_type"] == "pump"
    metrics["pump_by_month"] = {mo: kpi(test[m], s_te[m.to_numpy()], thr)
                                for mo in sorted(month.unique()) for m in [pump & (month == mo)]}

    # PSI of key inputs and of the score: each month of validation + test compared with training
    later = pd.concat([X_va, X_te]).assign(
        score=np.r_[s_va, s_te],
        month=pd.concat([val, test])["snapshot_date"].dt.strftime("%Y-%m"),
    )
    ref = X_tr.assign(score=risk_score(lgbm.predict_proba(X_tr)[:, 1]))
    metrics["psi"] = {f: {mo: psi(ref[f], g[f]) for mo, g in later.groupby("month")}
                      for f in ["temp", "temp_dev", "vibration", "faults_major_30d", "score"]}

    metrics["holdout_aircraft"] = sorted(holdout)
    metrics["best_iteration"] = int(lgbm.best_iteration_)
    with open("artifacts/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=lambda o: o.item())   # numpy number -> Python number

    # --- 5. Explained examples, figures, summary ------------------------------------------------
    write_examples(test, X_te, s_te, thr, lgbm)
    figures(test, X_te, scores, metrics, lgbm)

    table = {k: {"threshold": metrics[k]["threshold"], "pr_auc": metrics[k]["pr_auc_test"], **metrics[k]["test"]}
             for k in ("lr", "lgbm")}
    print(pd.DataFrame(table).round(3))


def write_examples(test, X, s, thr, model):
    """3 true positives, 1 false positive, 1 false negative from the test period, with reasons."""
    t = test.assign(score=s)
    alert, pos = t["score"] >= thr, t["label"] == 1
    caught = t.loc[alert & pos, "removal_id"]

    picks = [
        # highest-scoring alert of 3 different removal events
        ("True positive", t[alert & pos].sort_values("score", ascending=False).drop_duplicates("removal_id").head(3)),
        # highest-scoring alert with no removal after it
        ("False positive", t[alert & ~pos].nlargest(1, "score")),
        # removal never alerted: its highest-scoring snapshot (closest miss)
        ("False negative", t[pos & ~t["removal_id"].isin(caught)].nlargest(1, "score")),
    ]

    lines = [f"# Example predictions (test, LightGBM, alert at risk score >= {thr})", ""]
    for kind, rows in picks:
        for (_, r), why in zip(rows.iterrows(), reasons(model, X.loc[rows.index])):
            lines += [f"## {kind}: {r['component_type']} {r['part_number']} ({r['manufacturer']}), "
                      f"{r['position_id']}, {r['snapshot_date'].date()}",
                      f"Risk score **{r['score']}**",
                      *[f"- {w}" for w in why],
                      ""]
    Path("artifacts/examples.md").write_text("\n".join(lines))


def figures(test, X_te, scores, metrics, lgbm):
    y = test["label"]
    names = {"lr": "Logistic Regression", "lgbm": "LightGBM"}

    # 1) Model comparison: precision-recall curve (left) and removals caught vs alert budget (right)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
    for k in names:
        p, r, _ = precision_recall_curve(y, scores[k][2])
        a.plot(r, p, label=f"{names[k]} (AP={metrics[k]['pr_auc_test']:.3f})")

        pts = [kpi(test, scores[k][1], t) for t in np.arange(80, 100, 0.25)]
        b.plot([100 * q["alert_rate_mean"] for q in pts], [q["event_recall"] for q in pts], label=names[k])

    a.set(xlabel="Recall (rows)", ylabel="Precision", title="Precision-recall (test)")
    b.axvline(5, ls="--", c="red")      # alert budget
    b.axhline(0.8, ls="--", c="red")    # recall target
    b.set(xlabel="Alerts per 100 active components", ylabel="Removals caught", title="Recall vs alert budget (test)")
    a.legend(); b.legend()
    fig.tight_layout(); fig.savefig("figures/model_comparison.png", dpi=120)

    # 2) Drift: PSI by month, 0.2 = investigate
    plt.figure(figsize=(8, 4))
    for f, by_month in metrics["psi"].items():
        plt.plot(list(by_month), list(by_month.values()), marker="o", label=f)
    plt.axhline(0.2, ls="--", c="red", label="PSI 0.2")
    plt.xticks(rotation=45); plt.ylabel("PSI vs train"); plt.title("Drift by month (val + test)")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig("figures/psi_by_month.png", dpi=120)

    # 3) Global explanation: SHAP values from LightGBM's built-in TreeSHAP (pred_contrib),
    #    last column is the base value. Categories are shown as codes for the colour scale.
    sample = X_te.sample(5000, random_state=42)
    contrib = lgbm.predict(sample, pred_contrib=True)[:, :-1]
    shown = sample.apply(lambda c: c.cat.codes if c.dtype == "category" else c)
    plt.figure()
    shap.summary_plot(contrib, shown, max_display=15, show=False)
    plt.tight_layout(); plt.savefig("figures/shap_summary.png", dpi=120)

    plt.close("all")


if __name__ == "__main__":
    main()
