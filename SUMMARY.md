# Unscheduled Component Removal Prediction: Short Report

**Task.** Score every installed aircraft component for the risk of an **unscheduled removal within the next 30 flight cycles**. Alert so that **≥ 80 % of removals are caught** with **≤ 5 alerts per 100 active components**.

**Links.** Code: `<GITHUB_URL>` · Mock dataset: `<HF_DATASET_URL>` · Full write-up: [REPORT.md](REPORT.md)

> Synthetic data. No real data was available, so `generate_data.py` simulates 150 aircraft, 1,500 positions, 6,043 serials, 3 years, 813,651 snapshots, **2.02 % positive**. It injects missing sensors, outliers, rare part numbers, sudden failures with no warning and drift in the last 6 months. The numbers show the method, not real-world performance.

## 1. Approach

| Step | Decision | Why |
|---|---|---|
| Unit | 1 row = 1 serial at 1 position on 1 scoring date (fleet-wide, every 2 days). Label = unscheduled removal within 30 cycles. Scheduled removals are negative. Rows whose window runs past the data end are dropped. | Matches a daily batch run in Maintenance Control. |
| Cleaning | Impossible readings (negative, ×10 per component-type range) set to NaN. LightGBM handles NaN natively. Logistic Regression uses median imputation and missing indicators. Categories unseen in train (new part numbers) become missing. | Garbage readings are errors, not signals. New part numbers must never break scoring. |
| Features | Usage (cycles since install/shop visit), sensor level, 5-snapshot mean and trend, deviation from the component-type baseline, fault counts over 30 days, prior removals, new-component flag. All computed backwards only. | Degradation shows up as level, trend and fault codes. |
| Imbalance | Class weights plus threshold choice. No SMOTE. | Synthetic rows would duplicate near-identical snapshots and risk leakage. |
| Split | By time: train 2023–2024, validation H1 2025, test H2 2025. **Purge** rows whose label window crosses a boundary. **22 of 150 aircraft held out** of training. All statistics fitted on train only. `check.py` asserts all of this. | Consecutive snapshots are near-duplicates, so a random split would inflate scores. |
| Models | **Logistic Regression** (interpretable baseline) vs **LightGBM** (non-linear, native NaN and categoricals). Same features, split and threshold rule. | Two popular, explainable models. |

## 2. Results (test period Jul–Dec 2025, threshold frozen on validation)

| | Logistic Regression | **LightGBM (selected)** |
|---|---|---|
| PR-AUC (random = 0.02) | 0.625 | **0.731** |
| Removals caught (event recall) | 83.7 % | **83.7 %** |
| Alerts / 100 active (mean / worst day) | 2.70 / 7.1 | **2.24 / 4.3** |
| Alert precision | 51 % | **66 %** |
| Missed removals / false-alarm alerts | 123 / 1,717 | **123 / 1,002** |

**Both meet the KPI on average.** Same recall, but LightGBM needs 42 % fewer false alarms and stays within budget every day (Logistic Regression peaks at 7.1).

**Threshold.** Chosen on validation only. Among thresholds meeting both constraints (≤ 5 alerts / 100, ≥ 80 % recall), take the one with the lowest assumed MRO cost: $50k per missed removal (AOG, delay) and $1.5k per false alarm (troubleshooting, no-fault-found). The result is risk score 90.8 / 100.

**Segments (LightGBM).** Unseen aircraft: 80.6 % recall, so the model learned component behaviour, not tail numbers. Missing-sensor rows: 67 % (weakest). New components: 54 % (13 events, too few to conclude).

## 3. Explanations

Each alert carries its **top 3 reasons** from LightGBM TreeSHAP, in plain language. Overall drivers: vibration above the type baseline, temperature above baseline, rising trends, cycles since shop visit.

| Case | Score | Top reasons |
|---|---|---|
| True positive, pump MFR_C | 99.9 | vibration +4.6 over baseline; temperature +28 °C; temperature rising |
| False positive, pump MFR_C, Dec 2025 | 99.9 | vibration +2.8; temperature +20 °C. Much of this is the injected temperature-sensor drift. |
| False negative, actuator MFR_G | 90.3 | vibration +1.2; 3,046 cycles since shop visit. Weak signature, just below 90.8. |

## 4. Deployment and monitoring

- **Daily batch scoring** after the nightly M&E and sensor load. The same `features.py` is used for training and scoring. The model file carries its threshold and fitted statistics. Every alert is logged with its model version.
- **Human in the loop.** Alerts go to the Maintenance Control dashboard, ranked by risk with reasons. An engineer decides: inspect, plan a replacement, or no action. The model is advisory and never triggers a removal on its own. Engineer dispositions flow back as labels.
- **Monitoring.** Data quality (missing rate, silent feeds), per-feature PSI, score PSI and alerts / 100, recall and precision once labels mature, and segment metrics. On the synthetic drift, temperature PSI crossed 0.2 in **October** (0.44 by December). Fleet recall still passed, but **pump alert precision fell from 0.74 to 0.23**: only segment metrics reveal it.
- **Retraining.** Monthly or on a trigger, using the same leakage-safe procedure. Champion/challenger on a recent out-of-time backtest, shadow scoring, one-click rollback. Fix sensor drift at the source before retraining.
- **New components** get fleet-level context plus `is_new_component`; unseen part numbers become missing and scoring never fails. **Missing data** is handled by NaN branches or indicators, and a sensor outage should itself raise a data-quality ticket.

## 5. Limitations and next steps

- Synthetic data encodes my assumptions about degradation. Absolute numbers will change on real data. The pipeline, split and evaluation carry over.
- Single time split, no confidence intervals. The test period was looked at once before switching to the cost-based threshold rule, so test numbers are slightly optimistic.
- Costs are illustrative. The risk score is a ranking, not a calibrated probability.
- About 12 % of failures have no precursor and cannot be caught by any model.
- **Next:** pilot on one real component family with engineers; rolling-origin backtests; survival / remaining-useful-life models; calibration and per-fleet thresholds; dedicated rules for infant mortality and sensor health.
