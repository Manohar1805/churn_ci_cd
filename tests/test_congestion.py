import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.congestion_api import app  # noqa: E402
import numpy as np
from src.congestion_features import FEATURES, TARGETS, UNUSED, build_training_frame  # noqa: E402

GOOD = {
    "cameraid": "CAM-001", "dateobserved": "2026-10-13T13:52:59Z", "junctionid": "JCT-28",
    "roadclass": "Local", "currentphaseid": "PH-0003", "signalphaseid": 1, "activecycletime": 70,
    "averagegapdistance": 13.4, "averageheadwaytime": 8.2, "averagequeuelength": 3,
    "averagevehiclespeed": 61.8, "avgdelaypercycle": 6.3, "intensity": 3, "meanoccupancy": 0.1,
    "meanqueuepercycle": 3.6, "occupancy": 0.1, "vehiclecount": 3, "speedlimit": 25,
    "totallanenumber": 2, "greentime": 30, "redtime": 55,
    "congestionindex": 0.26}
JAM = {**GOOD, "intensity": 8, "congestionindex": 0.8, "occupancy": 0.24, "meanoccupancy": 0.23, "vehiclecount": 8,
       "averagevehiclespeed": 50.0, "averagegapdistance": 9.5, "averageheadwaytime": 6.0,
       "averagequeuelength": 6}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _toy():
    rows = []
    for cam, base in (("A", 1.0), ("B", 10.0)):
        for i, ts in enumerate(["2026-10-13T10:00:00Z", "2026-10-13T10:15:00Z", "2026-10-13T10:30:00Z",
                                "2026-10-14T09:00:00Z"]):          # last one is after an overnight gap
            rows.append(dict(cameraid=cam, dateobserved=ts, avgdelaypercycle=base + i, congestionindex=.1 * (i + 1),
                             averagevehiclespeed=50 + i, occupancy=.1 + .01 * i, vehiclecount=i + 1,
                             roadsegmentid="R1", meanqueuepercycle=base + i, predicteddelay=0, predictedqueue=0))
    return pd.DataFrame(rows)


def test_targets_are_next_cycle_per_camera_and_not_across_gap():
    out = build_training_frame(_toy())
    a = out[out.cameraid == "A"].sort_values("dateobserved")
    assert list(a.next_delay) == [2.0, 3.0]             # 1.0 -> next 2.0, 2.0 -> next 3.0 (same camera only)
    assert list(a.next_queue) == [2.0, 3.0]
    assert len(out) == 4                                # no pair crosses the overnight gap


def test_inputs_exclude_targets_and_backwards_columns():
    assert not set(FEATURES) & set(TARGETS) and not set(FEATURES) & set(UNUSED)


def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    assert "next_delay" in client.get("/model-info").json()["test_metrics"]


def test_predict_ok(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["next_congestionindex"] <= 1 and body["next_delay"] >= 0 and body["next_queue"] >= 0
    assert body["next_congestion_level"] in {"low", "medium", "high"}


def test_batch(client):
    r = client.post("/predict-batch", json=[GOOD, JAM])
    assert r.status_code == 200 and len(r.json()) == 2


def test_validation(client):
    assert client.post("/predict", json={**GOOD, "occupancy": 1.7}).status_code == 422
    assert client.post("/predict-batch", json=[]).status_code == 422
