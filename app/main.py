"""FastAPI inference service. Loads the single pipeline artifact (features + model) at startup."""
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import date
from enum import Enum
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.features  # noqa: F401,E402  (needed so joblib can unpickle CleanAndEngineer)

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
log = logging.getLogger("churn-api")
logging.basicConfig(level=logging.INFO)
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_DIR / "churn_pipeline.joblib")
    state["meta"] = json.loads((MODEL_DIR / "metadata.json").read_text())
    log.info("model loaded, threshold=%.3f", state["meta"]["threshold"])
    yield
    state.clear()


app = FastAPI(title="Churn Prediction API", version="1.0.0", lifespan=lifespan)


class Contract(str, Enum):
    m2m = "Month-to-month"; one = "One year"; two = "Two year"


class Internet(str, Enum):
    fiber = "Fiber"; dsl = "DSL"; none = "None"


class Customer(BaseModel):
    """Input contract. Validation here = first line of defence against bad data."""
    signup_date: date
    age: float | None = Field(None, ge=18, le=100)
    gender: str
    city: str
    contract: Contract
    internet_service: Internet
    payment_method: str
    tenure_months: int = Field(ge=0, le=120)
    monthly_charges: float = Field(ge=0)
    total_charges: float | None = Field(None, ge=0)
    num_support_calls: int = Field(ge=0)
    late_payments: int = Field(ge=0)
    data_usage_gb: float | None = Field(None, ge=0)
    last_login_days: float = Field(ge=0)
    tech_support: str | None = None
    referred: int = Field(ge=0, le=1)

    model_config = {"json_schema_extra": {"example": {
        "signup_date": "2023-03-15", "age": 34, "gender": "Female", "city": "city_07",
        "contract": "Month-to-month", "internet_service": "Fiber", "payment_method": "Electronic check",
        "tenure_months": 21, "monthly_charges": 89.5, "total_charges": 1880.0, "num_support_calls": 4,
        "late_payments": 2, "data_usage_gb": 35.2, "last_login_days": 40, "tech_support": "No", "referred": 0}}}


class Prediction(BaseModel):
    churn_probability: float
    churn_prediction: bool
    threshold: float
    risk_band: str


def _to_frame(items: list[Customer]) -> pd.DataFrame:
    df = pd.DataFrame([c.model_dump(mode="json") for c in items])
    return df[state["meta"]["input_columns"]]          # enforce training column order


def _score(items: list[Customer]) -> list[Prediction]:
    thr = state["meta"]["threshold"]
    probs = state["model"].predict_proba(_to_frame(items))[:, 1]
    band = lambda p: "high" if p >= 2 * thr else "medium" if p >= thr else "low"
    return [Prediction(churn_probability=round(float(p), 4), churn_prediction=bool(p >= thr),
                       threshold=thr, risk_band=band(p)) for p in probs]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    m = state["meta"]
    return {"test_metrics": m["test_metrics"], "threshold": m["threshold"],
            "sklearn": m["sklearn"], "train_rows": m["train_rows"]}


@app.post("/predict", response_model=Prediction)
def predict(c: Customer):
    t = time.perf_counter()
    try:
        out = _score([c])[0]
    except Exception as e:                                   # log details, hide internals
        log.exception("prediction failed")
        raise HTTPException(500, "prediction failed") from e
    log.info("predict p=%.3f latency_ms=%.1f", out.churn_probability, (time.perf_counter() - t) * 1e3)
    return out


@app.post("/predict-batch", response_model=list[Prediction])
def predict_batch(items: list[Customer]):
    if not 0 < len(items) <= 1000:
        raise HTTPException(422, "batch size must be 1..1000")
    return _score(items)
