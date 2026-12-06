"""FastAPI service for long-trip inference."""
from __future__ import annotations

import json
import math
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.features import FEATURES

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/baseline.joblib"))
THRESHOLD_PATH = Path(os.getenv("THRESHOLD_PATH", "metrics/train.json"))


class TripFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    VendorID: int = Field(ge=1, le=2, strict=True)
    passenger_count: int = Field(ge=1, le=6, strict=True)
    RatecodeID: int = Field(ge=1, le=6, strict=True)
    PULocationID: int = Field(ge=1, le=265, strict=True)
    DOLocationID: int = Field(ge=1, le=265, strict=True)
    trip_distance: float = Field(gt=0, le=100, strict=True, allow_inf_nan=False)
    hour: int = Field(ge=0, le=23, strict=True)
    dow: int = Field(ge=0, le=6, strict=True)
    is_weekend: int = Field(ge=0, le=1, strict=True)

    @model_validator(mode="after")
    def weekend_matches_day(self) -> TripFeatures:
        expected = int(self.dow >= 5)
        if self.is_weekend != expected:
            raise ValueError("is_weekend must be 1 for Saturday/Sunday (dow 5/6), otherwise 0")
        return self


class PredictionResponse(BaseModel):
    predicted_class: Literal[0, 1]
    probability_long: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)


@dataclass(frozen=True)
class ModelArtifacts:
    model: Any
    threshold: float


def load_artifacts(
    model_path: Path = MODEL_PATH,
    threshold_path: Path = THRESHOLD_PATH,
) -> ModelArtifacts:
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    if not threshold_path.is_file():
        raise FileNotFoundError(f"Training threshold not found: {threshold_path}")

    model = joblib.load(model_path)
    if not callable(getattr(model, "predict_proba", None)):
        raise TypeError("The loaded model must provide predict_proba")

    try:
        metrics = json.loads(threshold_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid training metrics JSON: {threshold_path}") from exc

    threshold = metrics.get("threshold") if isinstance(metrics, dict) else None
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"Training metrics must contain a numeric threshold: {threshold_path}")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"Training threshold must be between 0 and 1, got {threshold}")

    return ModelArtifacts(model=model, threshold=float(threshold))


def create_app(artifact_loader: Callable[[], ModelArtifacts] | None = None) -> FastAPI:
    loader = artifact_loader or load_artifacts

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.artifacts = loader()
        yield

    application = FastAPI(
        title="NYC Taxi Long-Trip Inference",
        description="Predicts whether a taxi trip will exceed the training duration threshold.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health(request: Request) -> dict[str, str | bool]:
        return {"status": "ok", "model_loaded": hasattr(request.app.state, "artifacts")}

    @application.post("/predict", response_model=PredictionResponse)
    def predict(features: TripFeatures, request: Request) -> PredictionResponse:
        artifacts: ModelArtifacts = request.app.state.artifacts
        frame = pd.DataFrame([features.model_dump()], columns=FEATURES)
        probability = float(artifacts.model.predict_proba(frame)[0][1])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError(f"Model returned an invalid positive-class probability: {probability}")

        return PredictionResponse(
            predicted_class=int(probability >= artifacts.threshold),
            probability_long=probability,
            threshold=artifacts.threshold,
        )

    return application


app = create_app()
