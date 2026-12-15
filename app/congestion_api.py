"""FastAPI service for congestion prediction. Run: uvicorn app.congestion_api:app --port 8001"""
import json
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.congestion_features import add_time  # noqa: E402

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["models"] = joblib.load(ROOT / "models" / "congestion_pipelines.joblib")
    state["meta"] = json.loads((ROOT / "models" / "congestion_metadata.json").read_text())
    yield
    state.clear()


app = FastAPI(title="Traffic Congestion API", version="1.0.0", lifespan=lifespan)


class Observation(BaseModel):
    """One signal-cycle observation for a camera/junction."""
    cameraid: str
    dateobserved: datetime
    junctionid: str
    roadclass: str
    currentphaseid: str
    signalphaseid: int = Field(ge=0)
    activecycletime: float = Field(ge=0)
    averagegapdistance: float = Field(ge=0)
    averageheadwaytime: float = Field(ge=0)
    averagequeuelength: float = Field(ge=0)
    averagevehiclespeed: float = Field(ge=0)
    avgdelaypercycle: float = Field(ge=0)
    congestionindex: float = Field(ge=0, le=1)       # current-cycle index
    intensity: float = Field(ge=0)
    meanoccupancy: float = Field(ge=0, le=1)
    meanqueuepercycle: float = Field(ge=0)
    occupancy: float = Field(ge=0, le=1)
    vehiclecount: float = Field(ge=0)
    speedlimit: float = Field(gt=0)
    totallanenumber: int = Field(ge=1)
    greentime: float = Field(ge=0)
    redtime: float = Field(ge=0)
    model_config = {"json_schema_extra": {"example": {
        "cameraid": "CAM-001", "dateobserved": "2026-10-13T13:52:59Z", "junctionid": "JCT-28",
        "roadclass": "Local", "currentphaseid": "PH-0003", "signalphaseid": 1, "activecycletime": 70,
        "averagegapdistance": 13.4, "averageheadwaytime": 8.2, "averagequeuelength": 3,
        "averagevehiclespeed": 61.8, "avgdelaypercycle": 6.3, "intensity": 3, "meanoccupancy": 0.1,
        "meanqueuepercycle": 3.6, "occupancy": 0.1, "vehiclecount": 3, "speedlimit": 25,
        "totallanenumber": 2, "greentime": 30, "redtime": 55, "congestionindex": 0.26}}}


class Prediction(BaseModel):
    """Forecast for the NEXT signal cycle at this camera."""
    next_congestionindex: float
    next_congestion_level: str
    next_delay: float
    next_queue: float


def _level(ci: float) -> str:
    return "low" if ci < 0.33 else "medium" if ci < 0.66 else "high"


def _score(items: list[Observation]) -> list[Prediction]:
    df = add_time(pd.DataFrame([o.model_dump(mode="json") for o in items]))
    m, feats = state["models"], state["meta"]["features"]
    ci = m["next_congestionindex"].predict(df[feats]).clip(0, 1)
    delay = m["next_delay"].predict(df[feats]).clip(min=0)
    queue = m["next_queue"].predict(df[feats]).clip(min=0)
    return [Prediction(next_congestionindex=round(float(c), 4), next_congestion_level=_level(float(c)),
                       next_delay=round(float(d), 3), next_queue=round(float(q), 3))
            for c, d, q in zip(ci, delay, queue)]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "models" in state}


@app.get("/model-info")
def model_info():
    m = state["meta"]
    return {k: m[k] for k in ("chosen_models", "test_metrics", "split", "train_rows")}


@app.post("/predict", response_model=Prediction)
def predict(o: Observation):
    return _score([o])[0]


@app.post("/predict-batch", response_model=list[Prediction])
def predict_batch(items: list[Observation]):
    if not 0 < len(items) <= 1000:
        raise HTTPException(422, "batch size must be 1..1000")
    return _score(items)
