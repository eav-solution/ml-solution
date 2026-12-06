# Predicting Unscheduled Component Removals: Two Models

**Links.** Code: `<GITHUB_URL>` · Mock dataset: `<HF_DATASET_URL>`

**Problem.** For each installed aircraft component, predict whether it will have an **unscheduled removal within the next 30 flight cycles**. Alerts must catch **≥ 80 % of removals** with **≤ 5 alerts per 100 active components** per scoring run.

**Data.** Synthetic, because no real data was available: 150 aircraft, 6,043 component serials, 3 years, 813,651 snapshots, **2 % positive**. It includes missing sensors, outliers, new part numbers, sudden failures with no warning and drift in the last 6 months. The numbers show the method, not real-world performance.

## Result (test period Jul–Dec 2025)

| | Logistic Regression | **LightGBM (selected)** |
|---|---|---|
| PR-AUC (random = 0.02) | 0.625 | **0.731** |
| Removals caught | 83.7 % | **83.7 %** |
| Alerts per 100 components (mean / worst day) | 2.70 / 7.1 | **2.24 / 4.3** |
| Alerts that were real (precision) | 51 % | **66 %** |
| False alarms | 1,717 | **1,002** |

Both catch the same share of removals. LightGBM does it with **42 % fewer false alarms** and stays within the alert budget every day.

## 1. Data preparation and the two models

**One row** = one component on one scoring date (every 2 days). **Label** = 1 if that component has an unscheduled removal within the next 30 cycles.

**Preparation**
- Impossible sensor readings (negative, or above a per-component-type limit) become missing.
- Features look only backwards: sensor level, 5-snapshot average and trend, deviation from the normal level of that component type, fault codes in the last 30 days, cycles since shop visit, prior removals, a "new component" flag.
- Imbalance (2 % positives) is handled with class weights and the threshold choice. No synthetic oversampling.

**Split (no leakage)**
```
 2023-01 ─────────── 2024-12 │ 2025-01 ── 2025-06 │ 2025-07 ── 2025-12
          TRAIN              │    VALIDATION      │       TEST
   (85 % of aircraft)      purge  (threshold)   purge  (final result)
```
- Split by time, never at random: consecutive snapshots are near-duplicates.
- **Purge:** drop rows whose 30-cycle label window crosses into the next period.
- 22 of 150 aircraft never appear in training, to test on unseen aircraft.
- Baselines and category lists are learned from training data only.

### Model 1: Logistic Regression

- **How it works:** adds up the features, each multiplied by a learned weight, and turns the total into a probability. A positive weight means "this raises the risk".
- **What it needs:** missing values filled in (median plus a "was missing" flag), numbers on the same scale, categories turned into 0/1 columns.
- **Strength:** simple and fully transparent: one weight per feature, easy to audit.
- **Weakness:** each feature acts on its own and in a straight line. It cannot learn "high vibration matters only when temperature is also rising".

### Model 2: LightGBM (gradient-boosted trees)

- **How it works:** builds hundreds of small decision trees one after another. Each new tree corrects the mistakes of the trees before it, and the final score combines all of them.
- **What it needs:** almost nothing. It handles missing values and categories itself.
- **Strength:** learns thresholds and combinations of features (for example vibration and temperature rising together), which matches how components degrade. Usually the best choice for table data.
- **Weakness:** harder to read than one weight per feature, so we explain each prediction with SHAP (section 3).

| | Logistic Regression | LightGBM |
|---|---|---|
| Shape of the model | one weighted sum | many small trees |
| Interactions between features | no | yes |
| Missing values / categories | must be prepared | handled natively |
| Explaining a prediction | read the weights | SHAP per prediction |
| Role here | baseline, sanity check | model to deploy |

## 2. Evaluation and threshold

- **Removals caught (event recall):** share of removals that got at least one alert in the 30 cycles before. This is the KPI.
- **Alerts per 100 components:** alerts ÷ active components on each scoring date. This is the workload budget.
- **PR-AUC:** compares models without picking a threshold. Better than ROC-AUC when only 2 % are positive.

**Threshold.** Chosen on validation only, then frozen. Keep the thresholds that meet both KPI limits. Among them, take the one with the lowest assumed cost: **$50,000 per missed removal** (AOG, delay) and **$1,500 per false alarm** (troubleshooting). For LightGBM this gives a risk score of **90.8 / 100**.

![Model comparison](figures/model_comparison.png)

Right chart: at every alert budget, LightGBM catches more removals. About 12 % of failures give no warning, so no model can catch them.

**Hard cases (LightGBM):** unseen aircraft 80.6 % caught; components with a missing sensor 67 %; brand-new components 54 % (only 13 events).

## 3. Example predictions and explanations

Each alert comes with its **top 3 reasons**: the features that pushed this component's risk up the most (SHAP values from LightGBM).

![SHAP summary](figures/shap_summary.png)

Vibration above the normal level for the component type is the strongest driver, then temperature above normal and rising trends.

| Case | Score | Top reasons |
|---|---|---|
| Caught: pump, Jul 2025 | 99.9 | vibration +4.6 above normal; temperature +28 °C; temperature rising |
| Caught: generator, Sep 2025 | 99.9 | vibration +6.6; temperature +17 °C; vibration rising |
| False alarm: pump, Dec 2025 | 99.9 | vibration +2.8; temperature +20 °C. Much of this is the injected sensor drift. |
| Missed: actuator, Sep 2025 | 90.3 | weak signature, just below 90.8 |

All 5 examples: `artifacts/examples.md`.

## 4. Deployment and monitoring

- **Daily batch:** after the nightly data load, score every active component with the same feature code used in training. The saved model carries its threshold and fitted statistics.
- **Human in the loop:** alerts go to Maintenance Control, ranked by risk with reasons. An engineer decides: inspect, plan a replacement, or no action. The model never removes a part on its own. Engineer decisions flow back as labels.
- **Monitoring:** missing-data rate, drift per feature (PSI), alerts per 100 per day, recall and precision once outcomes are known, the same metrics per component type.
- **Drift example:** in the synthetic data, pump temperature sensors start reading high in July 2025. PSI for temperature crosses the 0.2 alarm in October. Fleet recall still looks fine, but pump alert precision falls from 0.74 to 0.23: only per-segment monitoring shows it.

![PSI by month](figures/psi_by_month.png)

- **Retraining:** monthly or when a monitor fires, with the same split and threshold rule. A new model replaces the old one only if it does better on recent data. Fix sensor problems at the source first.
- **New components:** a "new component" flag plus fleet-level context; a new part number never breaks scoring. **Missing data:** handled by both models; a sensor outage should also raise a data-quality ticket.

## 5. Limitations and next steps

- Synthetic data reflects my assumptions about how components degrade. Real numbers will differ; the method carries over.
- One time split, no confidence intervals. The test period influenced one earlier decision (the threshold rule), so test results are slightly optimistic.
- Costs are assumptions, and the risk score is a ranking, not a calibrated probability.
- **Next:** pilot on real data for one component family; backtests over several time periods; survival models that predict *when*, not just *whether*; a dedicated rule for brand-new components.

How to run: see [README.md](README.md).
