"""Huấn luyện + so sánh 2 model, chọn threshold, đánh giá, giám sát drift.

Chạy:  python train.py   ->  artifacts/*.joblib, artifacts/metrics.json, artifacts/test_scored.csv, figures/*.png
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (CATEGORICALS, NUMERIC_FEATURES, TEST_START, TRAIN_END, VAL_END, VAL_START,
                      Winsorizer, add_features, to_risk_score, apply_baselines, apply_category_maps, clean, fit_baselines,
                      fit_category_maps, load_data, pick_holdout_aircraft, split)

MAX_ALERT_RATE = 0.05     # <= 5 alert / 100 linh kiện đang hoạt động, mỗi lần chấm
MIN_RECALL = 0.80         # bắt >= 80% số lần tháo thật

# ---------------------------------------------------------------------------
# Metric theo góc nhìn MRO
#   - scoring date = mỗi ngày snapshot (2 ngày/lần), chấm điểm mọi linh kiện đang hoạt động
#   - alert khi score >= threshold (dùng đúng điều kiện này ở mọi nơi)
#   - alert rate = số alert / số linh kiện đang hoạt động tại mỗi scoring date
#   - recall theo sự kiện = tỷ lệ lần tháo thật có >= 1 alert trong 30 cycles trước đó
# ---------------------------------------------------------------------------


def distinct_alert_rate(df: pd.DataFrame, scores, thr: float, block_days: int = 6) -> float:
    """Metric phụ (không phải KPI): chia kỳ thành các khối 6 ngày (~30 cycles),
    đếm số linh kiện KHÁC NHAU bị alert / số linh kiện đang hoạt động trong khối."""
    block = (df["snapshot_date"] - df["snapshot_date"].min()).dt.days // block_days
    alerted = df["component_serial"].where(np.asarray(scores) >= thr)
    return float((alerted.groupby(block).nunique() / df["component_serial"].groupby(block).nunique()).mean())


def _kpi_scanner(df: pd.DataFrame, scores):
    """Nguồn duy nhất tính KPI. Chuẩn bị sẵn mã ngày / mã sự kiện để thử hàng nghìn threshold thật nhanh."""
    scores = np.asarray(scores)
    d_codes, _ = pd.factorize(df["snapshot_date"])
    n_per_date = np.bincount(d_codes)
    pos = (df["label"] == 1).to_numpy()
    e_codes, events = pd.factorize(df["removal_id"].to_numpy()[pos])

    def evaluate(thr: float) -> dict:
        a = scores >= thr
        rate = np.bincount(d_codes, weights=a, minlength=len(n_per_date)) / n_per_date
        caught = np.bincount(e_codes, weights=a[pos], minlength=len(events)) > 0
        return {"alert_rate_mean": float(rate.mean()), "alert_rate_max": float(rate.max()),
                "event_recall": float(caught.mean()) if len(events) else None,
                "row_recall": float(a[pos].mean()) if pos.any() else None,
                "precision": float(pos[a].mean()) if a.any() else None,
                "missed_events": int((~caught).sum()), "false_alarms": int((a & ~pos).sum())}
    return evaluate


def choose_threshold(df: pd.DataFrame, scores, max_alert_rate: float = 0.05, min_recall: float = 0.80,
                     cost_miss: float = 50_000, cost_false_alarm: float = 1_500) -> tuple[float, dict]:
    """Trong các threshold đạt cả 2 ràng buộc (alert rate trung bình <= max_alert_rate, recall >= min_recall),
    chọn threshold có CHI PHÍ MRO (giả định) thấp nhất: số lần tháo bị bỏ sót x cost_miss + số báo động giả
    x cost_false_alarm. Không threshold nào đạt cả hai -> ưu tiên ngân sách alert, lấy threshold thấp nhất
    còn trong ngân sách (recall lớn nhất có thể)."""
    scores = np.asarray(scores)
    uniq = np.unique(scores)
    cands = uniq if len(uniq) <= 2000 else np.unique(np.quantile(scores, np.linspace(0.80, 1, 2001)))
    cands = np.append(cands, np.inf)        # 'không alert gì' luôn nằm trong ngân sách
    evaluate = _kpi_scanner(df, scores)
    results = [(t, evaluate(t)) for t in cands]
    feasible = [(t, r) for t, r in results if r["alert_rate_mean"] <= max_alert_rate + 1e-9]   # dung sai số thực
    good = [(t, r) for t, r in feasible if r["event_recall"] >= min_recall]
    if good:   # chi phí thấp nhất; hòa thì lấy threshold cao hơn (ít alert hơn)
        thr, info = min(good, key=lambda x: (mro_cost(x[1], cost_miss, cost_false_alarm), -x[0]))
    else:
        thr, info = min(feasible, key=lambda x: x[0])
    return float(thr), {**info, "met_kpi": bool(good)}


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index: < 0.1 ổn định, 0.1-0.2 cần để ý, > 0.2 drift đáng kể."""
    e = pd.Series(expected).dropna().to_numpy()
    a = pd.Series(actual).dropna().to_numpy()
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1))[1:-1])
    e_frac = np.bincount(np.digitize(e, edges), minlength=len(edges) + 1) / len(e)
    a_frac = np.bincount(np.digitize(a, edges), minlength=len(edges) + 1) / len(a)
    e_frac, a_frac = e_frac + 1e-6, a_frac + 1e-6
    return float(np.sum((a_frac - e_frac) * np.log(a_frac / e_frac)))


def mro_cost(r: dict, cost_miss: float = 50_000, cost_false_alarm: float = 1_500) -> float:
    """Chi phí GIẢ ĐỊNH từ kết quả của _kpi_scanner: bỏ sót 1 lần tháo (AOG/delay) vs 1 báo động giả."""
    return r["missed_events"] * cost_miss + r["false_alarms"] * cost_false_alarm


def evaluate(df: pd.DataFrame, scores, thr: float) -> dict:
    """Toàn bộ metric MRO của một model tại một threshold."""
    info = _kpi_scanner(df, scores)(thr)
    info["distinct_alert_rate"] = distinct_alert_rate(df, scores, thr)
    info["met_kpi"] = info["event_recall"] >= MIN_RECALL and info["alert_rate_mean"] <= MAX_ALERT_RATE + 1e-9
    return info


# ---------------------------------------------------------------------------
# Hai model
# ---------------------------------------------------------------------------

def build_lr(C: float) -> Pipeline:
    """Model 1 — Logistic Regression: baseline dễ giải thích (mỗi feature 1 hệ số)."""
    numeric = Pipeline([
        ("winsor", Winsorizer(0.01, 0.99)),                                 # outlier
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),   # missing + cột *_missing
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01)
    pre = ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICALS)])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(class_weight="balanced", C=C, max_iter=2000))])


def build_lgbm(scale_pos_weight: float) -> lgb.LGBMClassifier:
    """Model 2 — LightGBM: nhiều cây nhỏ, cây sau sửa lỗi cây trước; tự xử lý NaN và categorical."""
    return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31,
                              scale_pos_weight=scale_pos_weight, metric="average_precision",
                              random_state=42, verbose=-1)


def _segment(df, scores, thr, mask) -> dict:
    sub = df[mask.to_numpy()]
    s = np.asarray(scores)[mask.to_numpy()]
    if len(sub) == 0:
        return {"rows": 0}
    r = _kpi_scanner(sub, s)(thr)
    return {"rows": len(sub), "events": int(sub.loc[sub["label"] == 1, "removal_id"].nunique()),
            "event_recall": r["event_recall"], "alert_rate_mean": r["alert_rate_mean"]}


def main():
    Path("artifacts").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    # 1) Đọc + làm sạch + tạo feature
    snaps, removals = load_data()
    df = add_features(clean(snaps), removals)

    # 2) Chia dữ liệu: theo thời gian + giữ riêng 15% tàu bay + purge
    holdout = pick_holdout_aircraft(df["aircraft_id"])
    train, val, test = split(df, holdout)

    # 3) Thống kê chỉ fit trên train, rồi áp lên cả 3 tập
    baselines = fit_baselines(train)
    cat_maps = fit_category_maps(train)
    train, val, test = [apply_category_maps(apply_baselines(x, baselines), cat_maps) for x in (train, val, test)]
    cols = NUMERIC_FEATURES + CATEGORICALS
    y_tr, y_va = train["label"].to_numpy(), val["label"].to_numpy()

    # 4) Logistic Regression: chọn C theo PR-AUC trên validation
    best = None
    for C in (0.01, 0.1, 1.0):
        m = build_lr(C).fit(train[cols], y_tr)
        ap = average_precision_score(y_va, m.predict_proba(val[cols])[:, 1])
        print(f"LR C={C}: val PR-AUC={ap:.4f}")
        if best is None or ap > best[0]:
            best = (ap, C, m)
    lr = best[2]

    # 5) LightGBM: scale_pos_weight = neg/pos (xử lý mất cân bằng), early stopping trên validation
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    lgbm = build_lgbm(spw).fit(train[cols], y_tr, eval_X=(val[cols],), eval_y=(y_va,),
                               callbacks=[lgb.early_stopping(50, verbose=False)])
    print(f"LGBM: best_iteration={lgbm.best_iteration_}, scale_pos_weight={spw:.1f}")

    # 6) Chọn threshold trên VALIDATION, áp nguyên lên TEST
    metrics, scores = {}, {}
    for name, model in (("lr", lr), ("lgbm", lgbm)):
        p_va = model.predict_proba(val[cols])[:, 1]
        p_te = model.predict_proba(test[cols])[:, 1]
        # Alert và threshold dùng risk score 0-100 (1 chữ số thập phân) — đúng con số người dùng thấy
        s_va, s_te = to_risk_score(p_va), to_risk_score(p_te)
        thr, _ = choose_threshold(val, s_va, MAX_ALERT_RATE, MIN_RECALL)
        scores[name] = (s_va, s_te, thr, p_te)
        metrics[name] = {
            "threshold": thr,
            "pr_auc": {"val": average_precision_score(y_va, p_va), "test": average_precision_score(test["label"], p_te)},
            "roc_auc": {"val": roc_auc_score(y_va, p_va), "test": roc_auc_score(test["label"], p_te)},
            "val": evaluate(val, s_va, thr),
            "test": evaluate(test, s_te, thr),
        }
    metrics["lr"]["C"] = best[1]
    metrics["lgbm"]["best_iteration"] = int(lgbm.best_iteration_)

    # 7) Kết quả theo nhóm (LightGBM, test)
    s_va, s_te, thr, _ = scores["lgbm"]
    months = test["snapshot_date"].dt.to_period("M").astype(str)
    metrics["segments"] = {
        "seen_aircraft": _segment(test, s_te, thr, ~test["aircraft_id"].isin(holdout)),
        "unseen_aircraft": _segment(test, s_te, thr, test["aircraft_id"].isin(holdout)),
        "new_components": _segment(test, s_te, thr, test["is_new_component"] == 1),
        "sensors_missing_ge1": _segment(test, s_te, thr, test["n_sensors_missing"] >= 1),
        "by_month": {mo: _segment(test, s_te, thr, months == mo) for mo in sorted(months.unique())},
    }

    # 8) Drift: PSI giữa train và từng tháng của validation + test
    psi_feats = ["temp", "temp_dev", "vibration", "vibration_slope5", "faults_major_30d", "cycles_since_install"]
    s_tr = to_risk_score(lgbm.predict_proba(train[cols])[:, 1])
    later = pd.concat([val.assign(_s=s_va), test.assign(_s=s_te)])
    later_months = later["snapshot_date"].dt.to_period("M").astype(str)
    metrics["psi"] = {f: {mo: psi(train[f], later.loc[later_months == mo, f]) for mo in sorted(later_months.unique())}
                      for f in psi_feats}
    metrics["psi"]["score"] = {mo: psi(s_tr, later.loc[later_months == mo, "_s"]) for mo in sorted(later_months.unique())}

    metrics["split"] = {
        "train": ["2023-01-01", TRAIN_END], "val": [VAL_START, VAL_END], "test": [TEST_START, "2025-12-31"],
        "holdout_aircraft": sorted(holdout),
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "positive_rate": {"train": float(y_tr.mean()), "val": float(y_va.mean()), "test": float(test["label"].mean())},
        "events": {k: int(x.loc[x["label"] == 1, "removal_id"].nunique()) for k, x in
                   (("train", train), ("val", val), ("test", test))},
    }
    with open("artifacts/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=lambda o: o.item())   # numpy scalar -> số Python

    # 9) Lưu model (kèm mọi thứ cần để chấm điểm dữ liệu mới giống hệt lúc train)
    for name, model in (("lr", lr), ("lgbm", lgbm)):
        joblib.dump({"model": model, "threshold": scores[name][2], "baselines": baselines,
                     "category_maps": cat_maps, "numeric_features": NUMERIC_FEATURES,
                     "categoricals": CATEGORICALS}, f"artifacts/model_{name}.joblib")
    out = test.assign(score_lr=scores["lr"][1], score_lgbm=s_te, alert_lgbm=s_te >= thr)
    out.to_csv("artifacts/test_scored.csv", index=False)

    _figures(test, val, scores, lr, lgbm, cols, metrics)
    _print_summary(metrics)


def _figures(test, val, scores, lr, lgbm, cols, metrics):
    y_te = test["label"].to_numpy()
    names = {"lr": "Logistic Regression", "lgbm": "LightGBM"}

    # PR curve
    plt.figure(figsize=(6, 5))
    for k in ("lr", "lgbm"):
        p, r, _ = precision_recall_curve(y_te, scores[k][3])
        plt.plot(r, p, label=f"{names[k]} (AP={metrics[k]['pr_auc']['test']:.3f})")
    plt.axhline(y_te.mean(), ls=":", c="grey", label=f"Random ({y_te.mean():.3f})")
    plt.xlabel("Recall (row level)"); plt.ylabel("Precision"); plt.title("Precision-Recall curve (test)")
    plt.legend(); plt.tight_layout(); plt.savefig("figures/pr_curves.png", dpi=120); plt.close()

    # Recall theo sự kiện vs alert rate
    plt.figure(figsize=(6, 5))
    for k in ("lr", "lgbm"):
        ev = _kpi_scanner(test, scores[k][1])
        thrs = np.quantile(scores[k][1], np.linspace(0.80, 0.999, 120))
        pts = [ev(t) for t in thrs]
        plt.plot([p["alert_rate_mean"] * 100 for p in pts], [p["event_recall"] for p in pts], label=names[k])
        chosen = metrics[k]["test"]
        plt.scatter(chosen["alert_rate_mean"] * 100, chosen["event_recall"], zorder=5)
    plt.axvline(5, ls="--", c="red", lw=1); plt.axhline(0.8, ls="--", c="red", lw=1)
    plt.xlabel("Alerts per 100 active components (per scoring date)"); plt.ylabel("Event recall")
    plt.title("Removals caught vs alert budget (test)\n(dots = threshold chosen on validation)")
    plt.legend(); plt.tight_layout(); plt.savefig("figures/recall_vs_alert_rate.png", dpi=120); plt.close()

    # Phân bố score
    plt.figure(figsize=(6, 4))
    s = scores["lgbm"][1]
    plt.hist(s[y_te == 0], bins=60, alpha=0.6, label="No removal", log=True)
    plt.hist(s[y_te == 1], bins=60, alpha=0.6, label="Removal within 30 cycles", log=True)
    plt.axvline(scores["lgbm"][2], c="red", ls="--", label="Threshold")
    plt.xlabel("LightGBM risk score (0-100)"); plt.ylabel("Count (log)"); plt.legend(); plt.tight_layout()
    plt.savefig("figures/score_distribution.png", dpi=120); plt.close()

    # Calibration
    plt.figure(figsize=(5, 5))
    for k in ("lr", "lgbm"):
        pt, pp = calibration_curve(y_te, scores[k][3], n_bins=10, strategy="quantile")
        plt.plot(pp, pt, marker="o", label=names[k])
    plt.plot([0, 1], [0, 1], ls=":", c="grey")
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("Predicted probability"); plt.ylabel("Observed removal rate"); plt.title("Calibration (test)")
    plt.legend(); plt.tight_layout(); plt.savefig("figures/calibration.png", dpi=120); plt.close()

    # Hệ số Logistic Regression
    coef = pd.Series(lr.named_steps["clf"].coef_[0], index=lr.named_steps["pre"].get_feature_names_out())
    top = coef.reindex(coef.abs().sort_values(ascending=False).index[:15])[::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(top.index, top.values, color=np.where(top.values > 0, "tab:red", "tab:blue"))
    plt.xlabel("Standardised coefficient (red = raises risk)"); plt.title("Logistic Regression — top 15")
    plt.tight_layout(); plt.savefig("figures/lr_coefficients.png", dpi=120); plt.close()

    # SHAP (TreeSHAP sẵn có trong LightGBM qua pred_contrib)
    sample = test[cols].sample(min(5000, len(test)), random_state=42)
    contrib = lgbm.predict(sample, pred_contrib=True)[:, :-1]
    shown = sample.copy()
    for c in shown.select_dtypes("category"):
        shown[c] = shown[c].cat.codes
    shap.summary_plot(contrib, shown, max_display=15, show=False)
    plt.title("LightGBM — SHAP summary (test sample)"); plt.tight_layout()
    plt.savefig("figures/shap_summary.png", dpi=120); plt.close()

    # PSI theo tháng
    plt.figure(figsize=(8, 4.5))
    for f, by_m in metrics["psi"].items():
        plt.plot(list(by_m), list(by_m.values()), marker="o", label=f, lw=2.5 if f == "score" else 1.2)
    plt.axhline(0.2, ls="--", c="red", lw=1, label="PSI 0.2 (investigate)")
    plt.axvline(5.5, ls=":", c="grey"); plt.text(5.6, plt.ylim()[1] * 0.9, "test period →", fontsize=8)
    plt.xticks(rotation=45); plt.ylabel("PSI vs training data"); plt.title("Drift monitoring by month")
    plt.legend(fontsize=7, ncol=2); plt.tight_layout(); plt.savefig("figures/psi_by_month.png", dpi=120); plt.close()

    # Chi phí MRO giả định theo threshold (validation)
    s_va, _, thr, _ = scores["lgbm"]
    thrs = np.quantile(s_va, np.linspace(0.85, 0.999, 60))
    ev = _kpi_scanner(val, s_va)
    rates = [ev(t)["alert_rate_mean"] * 100 for t in thrs]
    costs = [mro_cost(ev(t)) / 1e6 for t in thrs]
    plt.figure(figsize=(6, 4))
    plt.plot(rates, costs, marker=".")
    plt.axvline(ev(thr)["alert_rate_mean"] * 100, c="red", ls="--", label="Chosen threshold")
    plt.xlabel("Alerts per 100 active components"); plt.ylabel("Expected cost (USD million, assumed)")
    plt.title("Assumed cost: missed removal $50k vs false alarm $1.5k (validation)")
    plt.legend(); plt.tight_layout(); plt.savefig("figures/cost_vs_threshold.png", dpi=120); plt.close()


def _print_summary(m):
    rows = ["threshold", "pr_auc", "roc_auc", "event_recall", "row_recall", "alert_rate_mean",
            "alert_rate_max", "precision", "distinct_alert_rate", "met_kpi"]
    print(f"\n{'TEST':<22}{'LogReg':>12}{'LightGBM':>12}")
    for r in rows:
        vals = []
        for k in ("lr", "lgbm"):
            v = m[k][r] if r == "threshold" else m[k][r]["test"] if r in ("pr_auc", "roc_auc") else m[k]["test"][r]
            vals.append(f"{v:>12.4f}" if not isinstance(v, bool) else f"{str(v):>12}")
        print(f"{r:<22}{''.join(vals)}")
    print("\nPSI(score) by month:", {k: round(v, 3) for k, v in m["psi"]["score"].items()})


if __name__ == "__main__":
    main()
