# Churn prediction: end-to-end ML practice project

Synthetic telecom-churn data (20k customers, 18.5% churn, deliberately messy) -> feature engineering
-> model comparison -> tuning -> threshold -> evaluation -> FastAPI -> Docker.

```
src/generate_data.py   build the messy dataset (missing, outliers, dups, leakage column)
src/features.py        CleanAndEngineer (stateless) + ColumnTransformer (stateful) = one Pipeline
src/train.py           CV, baselines, tuning, OOF threshold, test eval, plots, save artifact
app/main.py            FastAPI: /health /model-info /predict /predict-batch (pydantic validation)
tests/                 feature tests, API tests, behavioural sanity test
Dockerfile             slim image, non-root, healthcheck, pinned deps
notebooks/01_preprocessing_walkthrough.ipynb  19 preprocessing steps in industry order, why for each
INTERVIEW_GUIDE.md     topic map + questions + exercises  <-- start here
```

## Run it (uv-managed venv)
```bash
uv sync                            # creates .venv from pyproject.toml
uv run python src/generate_data.py # -> data/churn_raw.csv
uv run python src/train.py         # -> models/churn_pipeline.joblib, reports/evaluation.png
uv run pytest -q
uv run uvicorn app.main:app --reload   # http://localhost:8000/docs
uv run jupyter lab                 # then open notebooks/01_preprocessing_walkthrough.ipynb
# VS Code: pick interpreter .venv, or kernel "Python (churn-ml .venv)"
docker build -t churn-api:1.0 . && docker run -p 8000:8000 churn-api:1.0
```

## Results (test set, untouched until the end)
ROC-AUC ~0.79, PR-AUC ~0.47 (baseline 0.185), F1 ~0.49 at the OOF-chosen threshold, well calibrated.
