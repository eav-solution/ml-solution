# ml-solution

Predicts whether an aircraft component will have an **unscheduled removal within the next 30 flight cycles**. Proof of concept for an MRO organisation, built on synthetic data.

**Result (test period, LightGBM):** catches 84.2 % of removals with 2.1 alerts per 100 active components (KPI: ≥ 80 %, ≤ 5).

- Short report: **[SUMMARY.md](SUMMARY.md)** · full write-up: [REPORT.md](REPORT.md)
- Mock dataset: `<HF_DATASET_URL>` (card: [hf/README.md](hf/README.md)); `generate_data.py` regenerates it byte-for-byte

## Run

Needs Docker.

```bash
docker compose run --rm train                      # generate data, train, explain, self-check
docker compose run --rm test                       # unit tests
docker compose run --rm train python predict.py    # risk scores for latest date
```

## Files

| File | Purpose |
|---|---|
| `generate_data.py` | synthetic fleet, sensors, fault codes, removals |
| `features.py` | cleaning, features, leakage-safe split |
| `train.py` | Logistic Regression vs LightGBM, threshold, metrics, drift |
| `predict.py` | risk score + top-3 reasons per component |
| `check.py` | leakage + KPI assertions |
| `hf/README.md` | HuggingFace dataset card |
| `docs/` | design spec and implementation plan |
