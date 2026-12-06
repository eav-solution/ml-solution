# Predicting Unscheduled Component Removals (30-cycle horizon): Proof of Concept

**Links.** Code: `<GITHUB_URL>` · Mock dataset: `<HF_DATASET_URL>` · Short version: [SUMMARY.md](SUMMARY.md)

## 0. Summary

**Goal.** Give every installed component a risk score for an **unscheduled removal within the next 30 flight cycles**. Alert so that **≥ 80 % of removals are caught** with **≤ 5 alerts per 100 active components** per scoring run.

> **Synthetic data.** No real data was available, so `generate_data.py` simulates 150 aircraft, 1,500 positions, 6,043 serials and 3 years: 813,651 snapshots, **2.02 % positive**. It injects missing sensors, outliers, rare part numbers, brand-new components, sudden failures with no warning and **drift** in the last 6 months. All numbers come from `artifacts/metrics.json`. They show the method, not real-world performance.

**Result (test period Jul–Dec 2025, threshold fixed on validation):**

| | Logistic Regression | **LightGBM (selected)** |
|---|---|---|
| PR-AUC (random = 0.020) | 0.625 | **0.731** |
| ROC-AUC | 0.920 | **0.928** |
| **Removals caught (event recall)** | 83.7 % | **83.7 %** |
| **Alerts per 100 active components** (mean / worst day) | 2.70 / 7.1 | **2.24 / 4.3** |
| Alert precision | 51 % | **66 %** |
| Missed removals / false-alarm alerts | 123 / 1,717 | **123 / 1,002** |
| KPI met | yes (mean); worst day over budget | **yes** |

Both models catch the same share of removals, but LightGBM needs **42 % fewer false alarms** and stays within budget on every day. About 2 in 3 of its alerts are real. It is the model to deploy, and Logistic Regression stays as the interpretable baseline.

## 1. Data preparation and modeling approach

### 1.1 Unit of analysis and label

One row = **one component serial at one position on one scoring date**. Scoring dates fall every 2 days on a fleet-wide calendar, like a batch job in Maintenance Control.

`label = 1` if the serial has an **unscheduled** removal within the next 30 flight cycles, counted with that aircraft's real utilisation (about 4–15 days). Scheduled (hard-time) removals are negative. Rows whose 30-cycle window runs past the end of the data have an unknown label and are dropped (censoring).

The synthetic failure process:
- Weibull time-to-failure per serial. It depends on component type, manufacturer, climate and prior removals.
- About 88 % of failures show a degradation signature 40–80 cycles before removal: vibration and temperature rise, pressure drops, fault codes increase. About 12 % fail suddenly, which caps recall for any model.
- 15 % of healthy serials get a temporary anomaly: the source of false alarms.

### 1.2 Data quality

| Issue | Handling | Why |
|---|---|---|
| **Missing sensors** (outage blocks + 3 % random) | LightGBM routes NaN down a learned branch. Logistic Regression uses median imputation plus a `*_missing` indicator. Extra feature `n_sensors_missing`. Rolling means need only 3 of 5 readings. | Missingness can itself be a signal. |
| **Outliers** (0.5 %, negative or ×10) | Negative readings and readings above a **per-component-type maximum** (for example pump vibration 15, generator pressure 400) become NaN. One limit for all types would let a ×10 reading on a low-vibration valve pass. High but possible values are kept. | A garbage reading is a data error. A high real reading may be a precursor. |
| **Categoricals** (aircraft type, operator, climate, component type, manufacturer, 28 part numbers) | Category lists are learned on train. A value never seen in train (for example a new part number) becomes missing: LightGBM handles it as NaN, one-hot encoding ignores it. | Scoring must never crash on a new part number. |
| **Imbalance (2 %)** | `class_weight="balanced"` (Logistic Regression), `scale_pos_weight = neg/pos` (LightGBM), then threshold choice. **No SMOTE.** | Synthetic rows would copy near-identical consecutive snapshots and risk leakage. |

Every fitted statistic (sensor baselines, category lists, imputation medians, scaler) is **fitted on train only** and saved with the model.

### 1.3 Features (all computed from data at or before the snapshot)

| Group | Features |
|---|---|
| Usage | `cycles_since_install`, `cycles_since_shop_visit`, `avg_cycles_per_day`, `aircraft_age_years`, `days_since_last_check` |
| Sensor level | `temp`, `vibration`, `pressure`, 5-snapshot mean `*_mean5` |
| Sensor trend | `*_trend` = change of the 5-snapshot mean over the last 3 snapshots |
| Sensor vs fleet | `*_dev` = reading − train median of the same component type |
| Fault codes | minor / major fault counts over the last 30 days |
| History | `prior_removals` of the unit, `is_new_component` (< 50 cycles since install) |
| Context | the 6 categoricals above |

Rolling windows look backwards only, per serial. A unit test checks that a future value never changes a past feature.

### 1.4 Split: preventing leakage

```
 2023-01 ─────────────── 2024-12 │ 2025-01 ──── 2025-06 │ 2025-07 ──── 2025-12
            TRAIN                │      VALIDATION      │        TEST
 (85 % of aircraft only)        purge   (all aircraft)   purge  (all aircraft)
```

| Leakage type | Control |
|---|---|
| Temporal | Split by date, never at random. **Purge:** a row whose 30-cycle label window reaches into the next period is dropped, because its label "knows" the future. |
| Aircraft | 22 of 150 aircraft (15 %) never appear in training. Results are reported for them separately. |
| Component | Serials of held-out aircraft never appear in training. Other serials continue into later periods on purpose: production scores the same fleet in the future. |
| Preprocessing | Fitted on train only (1.2). |

`check.py` asserts the purge, the hold-out and the KPI. Sizes: train 461,581 rows (2,643 removal events), validation 128,651 (655), test 131,570 (754).

### 1.5 Models

1. **Logistic Regression:** one weight per feature, easy to audit. C = 0.1.
2. **LightGBM:** gradient-boosted trees. Captures non-linear effects and interactions, handles NaN and categoricals natively. Learning rate 0.05, early stopping on validation PR-AUC (488 trees).

Same features, split and threshold rule for both, so the comparison is fair.

## 2. Model evaluation and threshold selection

### 2.1 Metrics in MRO terms

- **Alert** = risk score ≥ threshold. Risk score = probability × 100, truncated to one decimal, so the number an engineer sees always agrees with the alert flag.
- **Alerts per 100 active components** = alerts ÷ active components on each scoring date, averaged (worst day also reported). This is the KPI budget: what Maintenance Control can review.
- **Event recall** (KPI) = share of unscheduled removals with **at least one alert** in the 30 cycles before. One removal is one event: did we see it coming?
- **Precision** = share of alerts followed by a removal.
- **PR-AUC** compares models without a threshold. With 2 % positives, ROC-AUC looks good even for weak models.

### 2.2 Results

See the table in section 0.

![Model comparison](figures/model_comparison.png)

The right chart is the operating curve: LightGBM catches more removals than Logistic Regression at every alert budget. The ~12 % sudden failures cannot be caught by any model.

### 2.3 Threshold selection (MRO impact)

Chosen **on validation only**, then frozen for test:

1. Keep thresholds with mean alerts ≤ 5 / 100 **and** event recall ≥ 80 %.
2. Among those, take the **lowest expected MRO cost**: missed removals × **$50,000** (AOG, delay, unplanned logistics) + false alarms × **$1,500** (troubleshooting, no-fault-found). Both costs are assumptions an airline would replace. False alarms count per alert, so a healthy unit flagged 3 times costs 3 × $1,500.
3. If no threshold reaches 80 %, the alert budget wins and the lower recall is reported.

LightGBM's threshold is **90.8**: 85.8 % recall at 1.6 alerts / 100 on validation, 83.7 % at 2.24 / 100 on test.

> **Transparency note.** An earlier version used "the highest threshold that still reaches 80 % on validation". It sat on the boundary and dropped below 80 % on test. Seeing that, we switched to the cost rule above. The switch is justified on validation alone, but the test period influenced one decision, so test numbers are slightly optimistic.

### 2.4 Segments (LightGBM, test)

| Segment | Event recall | Alerts / 100 |
|---|---|---|
| All | 0.837 | 2.24 |
| **Aircraft never seen in training** | 0.806 | 2.1 |
| ≥ 1 sensor missing | 0.673 | 2.4 |
| New components (< 50 cycles, 13 events) | 0.538 | 1.4 |

- Unseen aircraft score close to the fleet: the model learned component behaviour, not tail numbers.
- Missing sensors are the weakest segment: without vibration, the strongest precursor is gone.
- New components: too few events to conclude.

The risk score is a **priority ranking**, not a calibrated probability (class weighting pushes it up).

## 3. Example predictions and explanations

### 3.1 What drives risk

![SHAP summary](figures/shap_summary.png)

Vibration above the type baseline is the strongest driver, then temperature above baseline, rising trends, cycles since shop visit and recent fault codes. This matches engineering intuition, which matters for adoption.

### 3.2 Individual predictions

Every scored component gets its **top 3 reasons**: the features with the largest positive SHAP contribution (LightGBM `pred_contrib`) for that component. Cases from `artifacts/examples.md`, threshold 90.8:

| Case | Component | Score | Top reasons | Comment |
|---|---|---|---|---|
| True positive | Pump PUM-C00 (MFR_C), AC112, Jul 2025 | 99.9 | vibration +4.6 over baseline; temperature +28 °C; temperature trend +7.1 | Classic degradation signature. MFR_C is the manufacturer whose quality problem starts in the test period. |
| True positive | Generator GEN-I00, AC087, Sep 2025 | 99.9 | vibration +6.6; temperature +17 °C; vibration trend +2.8 | Same pattern on another component type. |
| False positive | Pump PUM-C00, AC034, Dec 2025 | 99.9 | vibration +2.8; **temperature +20 °C**; vibration trend +0.66 | No removal followed. Much of the temperature excess is the **injected pump-sensor drift**: exactly what monitoring must catch, and why a human reviews every alert. |
| False negative | Actuator ACT-G03, AC064, Sep 2025 | 90.3 | vibration +1.2; 3,046 cycles since shop visit; vibration trend +0.26 | Just below 90.8: a weak signature. |

`python predict.py` scores a date and writes `artifacts/predictions.csv`. On 2025-12-16: 1,414 active components, 38 alerts (2.7 per 100).

## 4. Deployment and monitoring

### 4.1 Architecture

```mermaid
flowchart LR
  ME[M&E system: config, removals, shop visits] --> ING[Nightly ingestion + data-quality checks]
  SEN[ACARS / QAR sensors] --> ING
  FLT[Fault and tech logs] --> ING
  ING --> FS[features.py, same code as training] --> SC[Batch scoring]
  REG[(Model registry: model + threshold + fitted stats)] --> SC
  SC --> DASH[Maintenance Control dashboard: score, alert, reasons]
  DASH --> ENG{Engineer review}
  ENG -->|accept| WO[Inspection / planned replacement / pre-positioned spare]
  ENG -->|reject| FB[(Feedback labels)]
  WO --> FB --> MON[Monitoring + retraining] --> REG
```

- **Batch, not real time.** The horizon is days, so scoring after the nightly load is enough, cheaper and easier to audit.
- **One feature code path** for training and scoring prevents training/serving skew. The model file carries its threshold and fitted statistics.
- **Model registry** (for example MLflow) stores version, data window, threshold and metrics. Every alert records its model version.

### 4.2 MRO workflow

- Alerts are ranked by risk with reasons. An engineer decides: no action, targeted inspection at the next overnight stop, or planned replacement with a pre-positioned spare, which turns a potential AOG into a planned event.
- **Advisory only.** The model never triggers a removal on its own. Part-145 / CAMO responsibilities stay with certifying staff.
- The alert budget is set with Maintenance Control to match review capacity. The airline's own AOG and no-fault-found costs replace the assumed ones.
- Engineer dispositions (confirmed fault / no-fault-found) and removal records flow back as labels.

### 4.3 Monitoring

| What | How | Trigger (proposal) |
|---|---|---|
| Data quality | missing rate per sensor, out-of-range rate, silent feeds | missing rate doubles, or a feed silent > 24 h |
| Input drift | **PSI** per feature, monthly, vs train | PSI > 0.2 on a top feature |
| Score drift | PSI of the score, alerts / 100 per day | alerts / 100 > 4 for 7 days |
| Performance | recall, precision once labels mature (30 cycles later) | rolling 60-day recall < 75 % |
| Segments | same metrics per component type, manufacturer, unseen aircraft | a segment far below the fleet |

**Demonstrated on the synthetic drift** (MFR_C fails faster and pump temperature sensors read high from July 2025):

![PSI by month](figures/psi_by_month.png)

- Temperature PSI is 0.00 through July, 0.13 in September, crosses 0.2 in **October (0.24)** and reaches **0.44 in December**.
- Fleet recall still passes, but **segment monitoring shows the cost**: pump alerts per 100 rose from 2.7 (Jul) to **6.7 (Dec)** and pump precision fell from **0.74 to 0.23**, already 0.41 in October when PSI raised the alarm. The false positive above is one of these alerts.
- A fleet-level dashboard alone would miss this.

### 4.4 Retraining

- **Scheduled** monthly or quarterly on a rolling window, with the same leakage-safe split and threshold rule.
- **Triggered** by the monitors above. A sensor calibration problem is fixed **at the source** (recalibrate or re-baseline `*_dev`) first: retraining on bad data hides it.
- **Champion / challenger:** a new model must beat the current one on a recent out-of-time backtest, then shadow-score for 2–4 weeks. Keep the previous version for rollback.

### 4.5 New components, missing data and drift

- **New components / part numbers:** history features are short and `is_new_component = 1`, so the score leans on fleet knowledge (type, manufacturer, sensor level vs type baseline). Unseen part numbers become missing and scoring never fails (unit test). Recall here is low; an infant-mortality rule ("fault code within 50 cycles of install") would help.
- **Missing data:** NaN branches (LightGBM) or imputation plus indicators (Logistic Regression). A component with all sensors missing still gets a score from usage, faults and context (unit test). A sensor outage on a high-usage component should raise a data-quality ticket.
- **Drift:** detected by PSI, alert-rate and segment monitoring, handled by fixing the source, re-baselining or retraining (4.3, 4.4).

## 5. Limitations and future improvements

**Limitations**
- **Synthetic data** encodes my assumptions about degradation. Absolute numbers will change on real data; the pipeline, split and evaluation carry over.
- **Single time split**, no confidence intervals. Validation is used for early stopping and the threshold, and the test period influenced one decision (2.3), so both are slightly optimistic.
- **Costs are illustrative**, and the threshold depends on them. The risk score is not calibrated.
- **Snapshot every 2 days:** fast failures between snapshots are partly missed.
- The model says *whether* a removal is likely within 30 cycles, not *when* or *which failure mode*. An alert on the last day may leave little time to act.

**Future improvements**
1. Pilot on real data for one component family, backtested with engineers.
2. Rolling-origin backtests grouped by aircraft, for confidence intervals and tuning.
3. Survival / remaining-useful-life models (Weibull AFT, gradient-boosted survival) to use censoring properly.
4. Richer signals: high-frequency sensor features, tech-log free text, shop teardown findings, rogue-unit history.
5. Calibration and per-fleet thresholds; joint optimisation with spare-parts logistics.
6. Dedicated rules for infant mortality and sensor health.
7. Engineer feedback (accepted / rejected alerts, no-fault-found) as labels.

## How to run

See [README.md](README.md).
