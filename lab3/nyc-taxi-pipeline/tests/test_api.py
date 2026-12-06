from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from api import ModelArtifacts, create_app, load_artifacts


class DummyModel:
    def predict_proba(self, frame: Any) -> list[list[float]]:
        assert list(frame.columns) == [
            "VendorID", "passenger_count", "RatecodeID", "PULocationID", "DOLocationID",
            "trip_distance", "hour", "dow", "is_weekend",
        ]
        return [[0.35, 0.65]]


def _client() -> TestClient:
    app = create_app(lambda: ModelArtifacts(model=DummyModel(), threshold=0.6))
    return TestClient(app)


def _request_body() -> dict:
    return {
        "VendorID": 1,
        "passenger_count": 1,
        "RatecodeID": 1,
        "PULocationID": 161,
        "DOLocationID": 237,
        "trip_distance": 2.4,
        "hour": 15,
        "dow": 0,
        "is_weekend": 0,
    }


def test_health_reports_loaded_model():
    with _client() as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_probability_and_threshold_class():
    with _client() as client:
        response = client.post("/predict", json=_request_body())

    assert response.status_code == 200
    assert response.json() == {
        "predicted_class": 1,
        "probability_long": 0.65,
        "threshold": 0.6,
    }


def test_predict_rejects_wrong_input_type():
    body = _request_body()
    body["hour"] = "15"

    with _client() as client:
        response = client.post("/predict", json=body)

    assert response.status_code == 422


def test_predict_rejects_inconsistent_weekend_flag():
    body = _request_body()
    body["dow"] = 6

    with _client() as client:
        response = client.post("/predict", json=body)

    assert response.status_code == 422


def test_load_artifacts_reads_model_and_threshold(tmp_path):
    import joblib

    model_path = tmp_path / "baseline.joblib"
    threshold_path = tmp_path / "train.json"
    joblib.dump(DummyModel(), model_path)
    threshold_path.write_text('{"threshold": 0.6}', encoding="utf-8")

    artifacts = load_artifacts(model_path, threshold_path)

    assert isinstance(artifacts.model, DummyModel)
    assert artifacts.threshold == 0.6


def test_load_artifacts_fails_when_model_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Trained model not found"):
        load_artifacts(tmp_path / "missing.joblib", tmp_path / "train.json")
