# ml-solution

Predicts whether an aircraft component will have an **unscheduled removal within the next 30 flight cycles**. Proof of concept for an MRO organisation, built on synthetic data.

**Result (test period, LightGBM):** catches 83.7 % of removals with 2.2 alerts per 100 active components (KPI: ≥ 80 %, ≤ 5).

- Report (concept, the two models, results, how to implement the tool): **[ml-solution-report.pptx](ml-solution-report.pptx)**
- Mock dataset: https://huggingface.co/datasets/eav-solution/mro-unscheduled-removals ([card](hf/README.md))

## Run

Needs Docker.

```bash
docker compose run --rm train                      # generate data, train, self-check
docker compose run --rm test                       # unit tests
docker compose run --rm train python predict.py    # risk scores for latest date
```

## Where to look

| Criterion | Code |
|---|---|
| Data preparation | `features.py`: `add_features` (sensor errors, rolling features), `apply_prep` (baselines, unseen categories) |
| Data splitting | `features.py`: `split` (time split, purge, held-out aircraft); `check.py` asserts it |
| Modeling | `train.py`: `main` (Logistic Regression vs LightGBM) |
| Evaluation | `train.py`: `kpi`, `choose_threshold` (alert budget, recall, assumed MRO cost) |
| Explainability | `predict.py`: `reasons` (top-3 SHAP drivers per component) |
| Production / drift | `predict.py`: `score`; `train.py`: `psi`, segments |

`generate_data.py` only builds the synthetic dataset (card: `hf/README.md`). Tests: `tests/test_core.py`.
