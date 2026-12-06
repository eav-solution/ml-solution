# Predicting Unscheduled Component Removals (30-cycle horizon): Proof of Concept

**Links.** Code: `<GITHUB_URL>` · Mock dataset: `<HF_DATASET_URL>` · Short version: [SUMMARY.md](SUMMARY.md)

## 0. Summary

**Goal.** For every installed component, produce a risk score that the component will have an **unscheduled removal within the next 30 flight cycles**. Then raise alerts so that **≥ 80 % of actual removals are caught** while generating **≤ 5 alerts per 100 active components**.

> **Disclaimer: synthetic data.** No real dataset was available, so a realistic synthetic MRO dataset was generated (`generate_data.py`). It contains 150 aircraft, 1,500 installation positions, 6,043 component serials and 3 years of data (813,651 snapshots, **2.02 % positive**). The data has deliberately injected missing sensor values, outliers, high-cardinality categoricals, brand-new components and **drift** in the last 6 months. All numbers below come from this data and from `artifacts/metrics.json`. They show the *method*, not real-world performance.

**Result (test period Jul–Dec 2025, threshold fixed on validation):**

| | Logistic Regression | **LightGBM (selected)** |
|---|---|---|
| PR-AUC (test) | 0.651 | **0.723** |
| ROC-AUC (test) | 0.920 | **0.926** |
| **Removals caught (event recall)** | 83.0 % | **84.2 %** |
| **Alerts per 100 active components** (mean / worst day) | 2.48 / 4.29 | **2.13 / 4.00** |
| Alert precision | 55.3 % | **68.1 %** |
| KPI met (≥ 80 % recall, ≤ 5 alerts / 100) | yes | **yes** |

LightGBM catches more removals with fewer alerts, and about 2 of every 3 alerts are real (Logistic Regression: about 1 in 2). It is the model to deploy. Logistic Regression stays as an interpretable baseline and a sanity check.

**How to run** (Docker Compose; LightGBM needs OpenMP, which the image provides):

```bash
docker compose run --rm train   # generate data → train both models → 5 explained examples → self-check (~80 s)
docker compose run --rm test    # 25 unit tests (trains first if data/models are missing, e.g. fresh clone)
docker compose run --rm train python predict.py   # risk scores + reasons for the latest scoring date
```

| File | Role |
|---|---|
| `generate_data.py` | synthetic fleet, usage, sensors, fault codes, maintenance, removals |
| `features.py` | cleaning, feature engineering, leakage-safe split (shared by training and scoring) |
| `train.py` | both models, threshold selection, evaluation, drift (PSI), figures |
| `predict.py` | risk score + top-3 reasons per component; example explanations |
| `check.py` | assertions: no temporal / aircraft / component leakage, KPI met |

---

## 1. Data preparation and modeling approach

### 1.1 Unit of analysis and label

One row = **one component serial installed at one position on one aircraft, on one scoring date**. Scoring dates fall every 2 days on a fleet-wide calendar, so every active component is scored on the same days. That matches how an MRO control room would run a batch job.

`label = 1` if the serial has an **unscheduled** removal within the next 30 flight cycles, counted with that aircraft's real utilisation (30 cycles is about 4–15 days). Scheduled (hard-time) removals are **not** positives. Rows near the end of the data, whose 30-cycle window is not yet complete, have an unknown label and are dropped (censoring).

The synthetic failure process works as follows:
- Each serial has a Weibull time-to-failure. It depends on manufacturer, climate, cycles since shop visit and the number of prior removals of the unit.
- About 88 % of failures show a degradation signature 40–80 cycles before removal: vibration and temperature drift up, pressure drops, and fault codes become more frequent.
- About 12 % fail suddenly with no warning. This sets a realistic ceiling on recall.
- Healthy units sometimes show temporary anomalies. These are the source of false alarms.

### 1.2 Data quality handling

| Issue (as injected) | Handling | Why |
|---|---|---|
| **Missing sensor values**: ~5 % per sensor, partly in blocks (sensor outages), partly random | LightGBM uses missing values natively (it learns which branch NaN goes to). Logistic Regression uses median imputation fitted on train, plus a `*_missing` indicator per column. Extra feature `n_sensors_missing`. Rolling features (`mean5`, `slope5`) use the readings that are available, so one gap does not erase the trend. | Missingness can be informative (a failing sensor), and the indicator keeps that signal. |
| **Outliers**: 0.5 % of readings negative or ×10 | Physically impossible values become NaN. The valid range is set **per component type**, at about 1.5–5× the type's normal level: for example, pump vibration 0–15 and generator pressure 0–400. One range for all types would let a ×10 reading on a low-vibration valve pass as real. Values that are high but possible are kept. For Logistic Regression only, values are winsorised at the 1st/99th percentile of train. Trees are insensitive to scale. | A stuck or garbage sensor reading is a data error, not a signal. A high but possible reading may be a real precursor. |
| **Categoricals**: aircraft type, operator, climate, component type, manufacturer, 28 part numbers (some rare) | Values below 1 % of train are grouped into `other`. Unknown values at scoring time also map to `other`. Logistic Regression uses one-hot encoding (`handle_unknown="infrequent_if_exist"`). LightGBM uses native categorical splits. | New part numbers appear all the time in MRO, so scoring must never crash on them. |
| **Class imbalance (2 %)** | `class_weight="balanced"` (Logistic Regression) and `scale_pos_weight = 46.5` (LightGBM). The main lever is **threshold selection** (Section 2). **No SMOTE or oversampling.** | Synthetic minority rows would mix up near-duplicate consecutive snapshots of the same serial, risk leakage across the split, and distort scores. Weighting does not invent data. |

Every statistic used for cleaning or encoding (medians, percentiles, sensor baselines, kept categories, scaler) is **fitted on the training set only** and stored with the model.

### 1.3 Feature engineering (all computed from data at or before the snapshot)

| Group | Features |
|---|---|
| Usage | `cycles_since_install`, `cycles_since_shop_visit`, `avg_cycles_per_day`, `aircraft_age_years` |
| Sensor level | `temp`, `vibration`, `pressure`; 5-snapshot rolling mean `*_mean5` |
| Sensor trend | 5-snapshot OLS slope `*_slope5` (is it getting worse?) |
| Sensor vs fleet | `*_dev` = reading − median of the same component type (baseline from train) |
| Fault codes | minor/major counts in the last 30 and 90 days; `days_since_last_fault` |
| Maintenance history | `prior_removals` of the unit; `position_prior_unsched_removals` (unscheduled removals at this position **before** the snapshot); `days_since_last_check` |
| New component | `is_new_component` (< 50 cycles since install), `history_length` |
| Context | aircraft type, operator, climate zone, component type, manufacturer, part number |

Rolling windows look **backwards only**, per serial. A unit test checks that changing a future value never changes a past feature.

### 1.4 Data split: preventing leakage

```
 2023-01 ─────────────── 2024-12 │ 2025-01 ──── 2025-06 │ 2025-07 ──── 2025-12
            TRAIN                │      VALIDATION      │        TEST
 (85 % of aircraft only)        purge   (all aircraft)   purge  (all aircraft)
                                 │ threshold, early stop│ final estimate (see §5 caveat)
```

| Leakage type | Control |
|---|---|
| **Temporal** | Split by date, never at random. **Purge gap**: a training row whose 30-cycle label window reaches into the validation period is dropped, because its label "knows" the future (same between validation and test). |
| **Aircraft-level** | 22 of 150 aircraft (15 %) are **held out completely** from training and appear only in validation and test. Results are reported separately for seen and unseen aircraft. |
| **Component-level** | Serials of held-out aircraft never appear in training (checked in `check.py`). Serials on the other aircraft do continue into later periods. That is intended: in production we score *the same fleet in the future*. The time split plus the purge guarantees the model never sees a label from the future. |
| **Preprocessing** | All fitted statistics come from train only (Section 1.2). |

Why no random split: consecutive snapshots of one serial are almost identical. With a random split, the model would see the day before and the day after a test row, and the score would be inflated.

Final sizes: train 461,581 rows (2,643 removal events), validation 128,651 (655), test 131,570 (754).

### 1.5 Models

1. **Logistic Regression** (baseline). One weight per feature, so it is easy to explain and audit. The regularisation strength C was chosen from {0.01, 0.1, 1} on validation PR-AUC (C = 0.1).
2. **LightGBM** (gradient-boosted trees). Many small trees, each one correcting the errors of the previous ones. It is the industry standard for tabular data: it captures non-linear effects and interactions (for example, temperature matters more for a pump in a hot climate), and it handles NaN and categoricals natively. Settings: 500 trees maximum, learning rate 0.05, 31 leaves, early stopping on validation PR-AUC (stopped at 472 trees).

Both use the same features, split and threshold procedure, so the comparison is fair.

---

## 2. Model evaluation and threshold selection

### 2.1 Metrics defined in MRO terms

- **Scoring date** = every 2 days. All active components are scored.
- **Alert** = risk score ≥ threshold.
- **Alerts per 100 active components** = number of alerts ÷ number of active components on a scoring date, averaged over the period (the worst day is reported too). This is the KPI budget, and it reflects what Maintenance Control can handle on a given day.
- **Event recall** (KPI) = share of actual unscheduled removals that had **at least one alert** in the 30 cycles before them. One removal is one event, which is the business question: did we see it coming?
- Also reported, for transparency: **row recall** (share of positive snapshots alerted), **precision** (share of alerts followed by a removal), and **distinct alert rate** (distinct components alerted per ~30-cycle block ÷ active components). The last one shows how many *different* units an engineer has to look at.
- **PR-AUC** is the main threshold-free metric for comparing models. With 2 % positives, ROC-AUC looks good even for weak models.

### 2.2 Results

| Test period | Logistic Regression | LightGBM |
|---|---|---|
| PR-AUC (random = 0.020) | 0.651 | **0.723** |
| ROC-AUC | 0.920 | **0.926** |
| Event recall | 0.830 | **0.842** |
| Row recall | 0.676 | **0.711** |
| Alerts / 100 active, mean (max day) | 2.48 (4.29) | **2.13 (4.00)** |
| Precision | 0.553 | **0.681** |
| Distinct components alerted / 100 per ~30-cycle block | 4.35 | **3.69** |
| Removals missed / false-alarm alerts | 128 / 1,450 | **119 / 882** |

![PR curves](figures/pr_curves.png)

![Recall vs alert budget](figures/recall_vs_alert_rate.png)

The second chart is the operating curve. LightGBM is above Logistic Regression at every alert budget. At 1.5 alerts / 100 it catches 81 % of removals (Logistic Regression 75 %), and at 5 / 100 it catches 88 % (85.5 %). The roughly 12 % of failures with no precursor cannot be caught by any model.

### 2.3 Threshold selection (based on MRO impact)

The threshold is chosen **on the validation period only** and then frozen for test.

1. Keep only thresholds that meet both operational constraints: mean alerts ≤ 5 per 100 active components, and event recall ≥ 80 %.
2. Among those, choose the one with the **lowest expected MRO cost**: missed removals × **$50,000** (AOG, delay or cancellation, unplanned spare logistics) + false-alarm alerts × **$1,500** (troubleshooting, possible no-fault-found removal). *Both costs are assumptions, and an airline would replace them with its own figures.* Misses are counted per removal event, but false alarms are counted per alert, so a healthy unit flagged on 3 scoring dates costs 3 × $1,500. That is deliberately conservative toward fewer alerts.
3. If no threshold meets both constraints, the alert budget wins and the real (lower) recall is reported.

LightGBM's selected threshold is a risk score of **91.5 / 100**. On validation it gives 86.4 % recall at 1.63 alerts / 100. On test it gives 84.2 % at 2.13 / 100. The risk score is truncated to one decimal and the alert compares that displayed value with the threshold, so what the engineer sees always agrees with the alert flag.

> **Transparency note.** The first version used "the highest threshold that still reaches 80 % on validation". It sat exactly on the boundary (80.2 % on validation) and **we saw that it dropped to 76.9 % on the test period**. We then switched to the cost-based rule above. The switch is justified on validation alone, because a rule with zero margin on validation is fragile. But the test period influenced one modelling decision, so test results are slightly optimistic. A clean confirmation would need a further out-of-time period (see §5).

![Cost vs threshold](figures/cost_vs_threshold.png)

### 2.4 Robustness by segment (LightGBM, test)

| Segment | Removal events | Event recall | Alerts / 100 |
|---|---|---|---|
| Aircraft seen in training | 646 | 0.848 | 2.14 |
| **Aircraft never seen in training** | 108 | 0.806 | 2.03 |
| New components (< 50 cycles) | 13 | 0.538 | 1.21 |
| ≥ 1 sensor missing / invalid | 254 | 0.673 | 2.08 |

- **Unseen aircraft:** performance is close to seen aircraft, so the model learned component behaviour rather than memorising tail numbers. These 22 aircraft never appear in *training*, but they are in the validation period, which was used for early stopping and the threshold.
- **Missing sensors:** this is the weakest segment. When the vibration sensor is out, the strongest precursor is gone and the model has to rely on fault codes and temperature.
- **New components:** too few events to conclude anything.

These two segments are priorities for monitoring (Section 4).

By month, event recall stayed between 0.79 and 0.87. Alerts / 100 rose from 1.85 (Jul) to **2.74 (Dec)**, mainly a symptom of drift (Section 4.3). Part of the late-December increase is a composition effect: the last few scoring dates contain fewer components, because snapshots whose 30-cycle window ran past the end of the data were censored. The worst-day figure (4.00 / 100) comes from that thin tail.

![Score distribution](figures/score_distribution.png)

**Calibration.** Class weighting pushes scores upward, so the risk score should be read as a **ranking / priority score (0–100)**, not as a literal probability. See the calibration plot below. If planners need probabilities, a calibration step (isotonic regression on validation) is a small addition.

![Calibration](figures/calibration.png)

---

## 3. Example predictions and explanations

### 3.1 What drives risk overall

**LightGBM, SHAP summary.** Each dot is one component-snapshot. Red means a high feature value. Dots to the right push the risk up.

![SHAP summary](figures/shap_summary.png)

- **Vibration above the fleet baseline** (`vibration_dev`) is by far the strongest driver, followed by **cycles since shop visit** (wear-out) and **temperature above baseline** (`temp_dev`).
- Rising trends (`vibration_slope5`, `temp_slope5`), recent fault codes and prior removals of the unit add to the risk.
- This matches engineering intuition. A reliability engineer can sanity-check it, which is essential for adoption.
- Two effects look counter-intuitive but make sense:
  - A high *raw* `vibration` lowers the score. Once `vibration_dev` is known, a high raw reading mostly means a component type that is naturally high-vibration, such as a generator.
  - Many earlier unscheduled removals at the *position* also lower the score, because the unit currently installed there was probably fitted recently.

**Logistic Regression coefficients** (standardised) tell the same story with a linear model:

![LR coefficients](figures/lr_coefficients.png)

### 3.2 Individual predictions

Every scored component gets its **top 3 reasons**: the features with the largest positive SHAP contribution for *that* component, written in plain language. These come from LightGBM's built-in TreeSHAP (`pred_contrib`). Five test cases follow (full tables in `artifacts/examples.md`). The alert threshold is 91.5.

| # | Case | Component | Score | Top reasons | Comment |
|---|---|---|---|---|---|
| 1 | ✅ True positive | Pump PUM-C00 (**MFR_C**), AC055, Oct 2025 | 99.9 | Vibration 2.48 above baseline; temperature 23.2 °C above baseline; vibration trending up (+0.43 / snapshot) | Classic degradation signature: level, temperature and trend agree, plus 3 major fault codes in 30 days. AC055 is a **held-out aircraft**, and MFR_C is the manufacturer whose quality problem starts in the test period. Caught anyway. |
| 2 | ✅ True positive | Actuator ACT-C00 (MFR_C), AC027 | 99.9 | Vibration 3.00 above baseline; temperature 19.6 °C above baseline; vibration trending up (+0.73) | Same pattern on a different component type, also on a held-out aircraft. The explanation tells the engineer where to look first. |
| 3 | ✅ True positive | Valve VAL-I01 (MFR_I), AC128 | 99.9 | Vibration 1.00 above baseline; temperature 13.0 °C above baseline; fault code today | A small absolute deviation for a valve (normal level about 1.0), so the per-type baseline is what makes it stand out. |
| 4 | ❌ False positive | Pump PUM-B01 (MFR_B), AC127, Nov 2025 | 99.9 | Vibration 3.31 above baseline; **temperature 18.3 °C above baseline**; vibration trending up | No removal followed. Part of the temperature excess comes from the **pump temperature sensor drift** injected in late 2025. This is exactly the failure mode drift monitoring must catch (Section 4.3), and the reason a human reviews every alert. |
| 5 | ❌ False negative | Pump PUM-C00 (MFR_C), AC047 | 90.2 (just below 91.5) | **Vibration sensor not reporting (missing data)**; fault code today; not enough recent vibration readings to see a trend | All three sensors were missing, so the strongest precursors were gone. The model still ranked it close to the threshold on fault codes alone. This shows why missing sensor data is itself a maintenance finding. |

Sample output of `predict.py` (scoring date 2025-12-16: 1,414 active components, 35 alerts = 2.5 per 100), written to `artifacts/predictions.csv`:

```
position   serial    type      part     risk  alert  reason_1
AC031-P07  SN001280  actuator  ACT-G03  99.9  True   Vibration 2.86 above the fleet baseline for this component type
AC023-P01  SN000934  valve     VAL-J02  99.9  True   Vibration 1.05 above the fleet baseline for this component type
...
```

---

## 4. Proposed deployment and monitoring approach

### 4.1 Architecture

```mermaid
flowchart LR
  subgraph Sources
    ME[M&E / MRO system<br/>AMOS, TRAX: config, removals,<br/>shop visits, work orders]
    SEN[Aircraft data<br/>ACARS / QAR sensor feeds]
    FLT[Fault & defect logs<br/>CMS / tech log]
  end
  Sources --> ING[Daily ingestion +<br/>data-quality checks]
  ING --> FS[Feature pipeline<br/>features.py, same code as training]
  FS --> SC[Batch scoring<br/>model from registry]
  REG[(Model registry<br/>versioned model + threshold<br/>+ fitted baselines)] --> SC
  SC --> OUT[(Risk table<br/>score, alert, top-3 reasons)]
  OUT --> DASH[Reliability / MCC dashboard]
  DASH --> ENG{Engineer review}
  ENG -->|accept| WO[Inspection task / work order<br/>pre-position spare]
  ENG -->|reject| FB
  WO --> FB[(Feedback: confirmed fault,<br/>no-fault-found, actual removal)]
  FB --> MON[Monitoring + retraining]
  MON --> REG
```

- **Batch, not real time.** The horizon is 30 cycles (days), so scoring once or twice a day after the nightly data load is enough. It is also cheaper and easier to audit than streaming.
- **One feature code path** (`features.py`) for training and scoring prevents training/serving skew. The model artifact carries everything fitted on train: baselines, category lists and threshold.
- **Model registry** (for example MLflow) stores model version, training data window, threshold, metrics and the git commit. Every alert records which model version produced it.

### 4.2 Integration with MRO workflows

- Alerts appear in the **Maintenance Control / Reliability Engineering** dashboard, ranked by risk score with the top-3 reasons and recent sensor trends.
- An engineer **reviews** each alert and decides: no action, a targeted inspection or troubleshooting task at the next overnight stop, or a planned replacement. Spares can be pre-positioned, which turns a potential AOG into a planned event.
- **Advisory only, with a human in the loop.** The model does not replace the approved maintenance programme or engineering judgement, and it never triggers a removal on its own (Part-145 / CAMO responsibilities stay with certifying staff).
- The **alert budget** (≤ 5 / 100) is set together with Maintenance Control to match daily review capacity. The cost assumptions should be replaced with the airline's own AOG, delay and NFF figures, and the threshold re-selected.
- **Feedback loop.** The engineer's disposition (confirmed fault / no-fault-found / not inspected) and the actual removal records flow back as labels. This also measures the real false-alarm cost.

### 4.3 Monitoring

| What | How | Action trigger (proposal) |
|---|---|---|
| Data quality | schema checks, % missing per sensor and source, out-of-range rate | missing rate doubles vs train, or a feed is silent for > 24 h |
| Input drift | **PSI** per feature, monthly, vs training data | PSI > 0.2 on a top-10 feature: investigate |
| Score drift | PSI of the score distribution; alerts / 100 per day | alerts / 100 > 4 for 7 days, or PSI(score) > 0.2 |
| Performance | event recall, precision, NFF rate, once labels mature (30 cycles later) | rolling 60-day recall < 75 %, or precision halves |
| Segments | the same metrics per component type, manufacturer, operator, unseen aircraft | any segment far below the fleet |

**Demonstrated on the synthetic drift.** In the last 6 months, two things change:
- Manufacturer MFR_C develops a quality problem. Its positive rate was about 1.3–2.0 % per quarter from 2023Q2 to 2025Q2, then rose to **3.6 %** in Q3 2025 and 2.5 % in Q4.
- The pump temperature sensors start reading high.

![PSI by month](figures/psi_by_month.png)

- PSI of `temp` is about 0.00 from Jan to Jul 2025, then rises to 0.13 in September, crosses the 0.2 alarm in **October (0.24)**, and reaches **0.44 in December**.
- Overall KPIs still pass (recall 0.84), but **segment monitoring shows the cost**. On pumps, alerts per 100 climbed from 2.6 (Jul) to **6.2 (Dec)**, and alert precision fell from **0.79 to 0.26**. It was already down to 0.47 in October, the same month PSI raised the alarm. Example 4 above is one of these drift-driven false alarms.
- A fleet-level dashboard alone would miss this. Per-feature PSI and segment metrics catch it.

### 4.4 Retraining

- **Scheduled:** monthly or quarterly, on a rolling window (for example the last 24 months), using exactly the same leakage-safe split and threshold procedure.
- **Triggered:** by the drift or performance triggers above. A sensor calibration change should first be fixed **at the source** (recalibrate, or re-baseline `*_dev` features), because retraining on bad data only hides it.
- **Champion / challenger:** a new model must beat the current one on a recent *out-of-time* backtest (event recall at the agreed budget, cost) before promotion. Shadow-score for 2–4 weeks, then switch. Keep the previous version for **one-click rollback**.

### 4.5 How the model handles new components, missing data and drift

- **New components and new part numbers:**
  - History features are naturally empty (`history_length = 0`, no slope yet), and `is_new_component = 1` tells the model so.
  - The score then relies on fleet-level knowledge: component type, manufacturer, aircraft, climate, current sensor levels versus the type baseline.
  - Unseen part numbers or manufacturers map to `other`, so scoring never fails. This is covered by unit tests.
  - Recall on this segment is lower (few events). Infant-mortality failures would be better covered by a dedicated rule (for example "fault code within 50 cycles of installation").
- **Missing data:**
  - LightGBM routes NaN down a learned branch, and Logistic Regression uses imputation plus a missing-indicator.
  - Rolling features bridge short sensor gaps, and impossible readings are treated as missing.
  - A component with *all* sensors missing still gets a score from usage, fault codes and context (unit test).
  - Because recall drops when the vibration sensor is out, a sensor outage on a high-usage component should itself raise a data-quality ticket.
- **Model drift:** detected by PSI, alert-rate and segment monitoring with matured labels. Handled by fixing the source, re-baselining or retraining under champion/challenger control (Sections 4.3 and 4.4).

---

## 5. Limitations and future improvements

**Limitations**
- **Synthetic data.** The generator encodes my assumptions about how degradation looks: a quadratic ramp in vibration and temperature, about 12 % sudden failures. Real failure physics, sensor noise and data gaps will be messier, so absolute numbers will change. The *pipeline, split and evaluation* carry over.
- **Single time split, no cross-validation.** Validation is also used for early stopping and threshold selection, so validation numbers are slightly optimistic. The test period was looked at once before the threshold rule was changed (see §2.3), so test numbers are also slightly optimistic. A further untouched out-of-time period would give the clean estimate. No confidence intervals are reported.
- **Cost figures ($50k / $1.5k) are illustrative.** The selected threshold depends on them.
- **Risk score is not calibrated.** It is a priority ranking, not a probability.
- **Snapshot every 2 days.** Fast failures between snapshots are partly missed. A real feed could score daily or per flight.
- **No root-cause or remaining-useful-life estimate.** The model says *whether* removal is likely within 30 cycles, not *when* or *which failure mode*.
- Event recall counts a removal as caught if *any* snapshot in its window alerted. If the alert came on the last day, there may not be enough time to act.

**Future improvements**
1. Validate on real airline data: start with one component family (for example bleed valves or hydraulic pumps) and a backtest with engineers.
2. **Rolling-origin backtesting** (several time folds, grouped by aircraft) to get confidence intervals and pick hyperparameters more robustly.
3. **Survival / remaining-useful-life models** (Cox, Weibull AFT, gradient-boosted survival) to rank by time-to-failure and use censoring properly.
4. Richer signals: raw high-frequency sensor features, maintenance free text (NLP on tech-log entries), shop teardown findings, and the reliability history of the specific unit (rogue units).
5. Probability calibration plus per-fleet thresholds. Optimise the alert budget jointly with spare-parts logistics.
6. A dedicated rule or model for infant mortality, and a sensor-health model for components with missing data.
7. Use engineer feedback (accepted / rejected alerts, NFF) as additional labels and as a direct measure of alert usefulness.
