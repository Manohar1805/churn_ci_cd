import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import app  # noqa: E402
from src.features import CleanAndEngineer, RAW_INPUT_COLS  # noqa: E402

GOOD = {"signup_date": "2023-03-15", "age": 34, "gender": "Female", "city": "city_07",
        "contract": "Month-to-month", "internet_service": "Fiber", "payment_method": "Electronic check",
        "tenure_months": 21, "monthly_charges": 89.5, "total_charges": 1880.0, "num_support_calls": 4,
        "late_payments": 2, "data_usage_gb": 35.2, "last_login_days": 40, "tech_support": "No", "referred": 0}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:      # context manager triggers lifespan (model load)
        yield c


def test_feature_engineering_handles_missing_and_outliers():
    row = pd.DataFrame([{**GOOD, "age": np.nan, "data_usage_gb": np.nan, "monthly_charges": 900.0,
                         "signup_date": pd.Timestamp("2023-03-15"), "payment_method": "BANK TRANSFER"}])
    out = CleanAndEngineer().transform(row[RAW_INPUT_COLS])
    assert out.loc[0, "age_missing"] == 1 and out.loc[0, "usage_missing"] == 1
    assert out.loc[0, "monthly_charges"] == 200.0          # capped
    assert out.loc[0, "payment_method"] == "Bank Transfer"  # normalised


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_ok(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert 0 <= r.json()["churn_probability"] <= 1


def test_nulls_allowed(client):
    r = client.post("/predict", json={**GOOD, "age": None, "data_usage_gb": None, "total_charges": None})
    assert r.status_code == 200


def test_risky_customer_scores_higher_than_loyal(client):
    loyal = {**GOOD, "contract": "Two year", "tenure_months": 60, "num_support_calls": 0,
             "late_payments": 0, "referred": 1, "tech_support": "Yes", "internet_service": "DSL",
             "payment_method": "Credit card", "monthly_charges": 50, "total_charges": 3000, "last_login_days": 2}
    p_risky = client.post("/predict", json=GOOD).json()["churn_probability"]
    p_loyal = client.post("/predict", json=loyal).json()["churn_probability"]
    assert p_risky > p_loyal + 0.2          # behavioural / sanity test


def test_validation_rejects_bad_input(client):
    assert client.post("/predict", json={**GOOD, "age": 5}).status_code == 422
    assert client.post("/predict", json={**GOOD, "contract": "Weekly"}).status_code == 422


def test_batch(client):
    r = client.post("/predict-batch", json=[GOOD, GOOD])
    assert r.status_code == 200 and len(r.json()) == 2
