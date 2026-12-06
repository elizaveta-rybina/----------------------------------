"""Стадия 5. Baseline-модель «длительная поездка» + трекинг экспериментов в MLflow.

Продолжение проекта из ЛР №3: читает data/processed/dataset.parquet, обучает модель,
логирует гиперпараметры, метрики (ROC-AUC, PR-AUC, F1, RMSE вероятностей) и артефакты в MLflow,
сохраняет веса в models/baseline.joblib, а метрики в metrics/train.json (под контролем DVC).
"""
from __future__ import annotations

import hashlib
import platform
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from src.config import METRICS_DIR, PROCESSED_PATH, ROOT, get_logger, load_params
from src.features import FEATURES, TARGET
from src.io_utils import read_parquet, write_json

log = get_logger("train")
MODEL_PATH = ROOT / "models" / "baseline.joblib"


def split(df: pd.DataFrame, p: dict):
    """Стратифицированное разбиение train/val/test (по умолчанию 60/20/20)."""
    X, y = df[FEATURES], df[TARGET].to_numpy()
    idx = np.arange(len(df))
    i_tr, i_te = train_test_split(idx, test_size=p["test_size"], stratify=y, random_state=p["seed"])
    i_tr, i_va = train_test_split(i_tr, test_size=p["val_size"], stratify=y[i_tr], random_state=p["seed"])
    return (X.iloc[i_tr], y[i_tr]), (X.iloc[i_va], y[i_va]), (X.iloc[i_te], y[i_te])


def build_model(p: dict) -> Pipeline:
    return Pipeline([("model", HistGradientBoostingClassifier(
        learning_rate=p["learning_rate"], max_depth=p["max_depth"], max_iter=p["max_iter"],
        random_state=p["seed"]))])


def best_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """Порог, максимизирующий F1 на валидации (при дисбалансе порог 0.5 не подходит)."""
    prec, rec, thr = precision_recall_curve(y, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[int(np.nanargmax(f1[:-1]))]) if len(thr) else 0.5


def evaluate(y: np.ndarray, proba: np.ndarray, thr: float) -> dict:
    pred = (proba >= thr).astype(int)
    brier = brier_score_loss(y, proba)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "f1": float(f1_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "rmse_proba": float(np.sqrt(brier)),
        "log_loss": float(log_loss(y, np.clip(proba, 1e-6, 1 - 1e-6))),
    }


def data_fingerprint(df: pd.DataFrame) -> str:
    return hashlib.md5(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()[:12]


def train(df: pd.DataFrame, params: dict, track: bool = True) -> tuple[Pipeline, dict]:
    p = params["train"]
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = split(df, p)
    model = build_model(p)
    w = compute_sample_weight("balanced", y_tr)

    def fit_and_score() -> dict:
        model.fit(X_tr, y_tr, model__sample_weight=w)
        proba_va = model.predict_proba(X_va)[:, 1]
        thr = best_threshold(y_va, proba_va)
        m_va = evaluate(y_va, proba_va, thr)
        m_te = evaluate(y_te, model.predict_proba(X_te)[:, 1], thr)
        return {"threshold": thr, "val": m_va, "test": m_te}

    if not track:
        return model, fit_and_score()

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment"])
    mlflow.sklearn.autolog(log_models=True, log_input_examples=True, log_model_signatures=True, silent=True)

    with mlflow.start_run(run_name="hgb_baseline"):
        mlflow.set_tags({"stage": "baseline", "model_family": "HistGradientBoosting",
                         "data_version": data_fingerprint(df), "python": platform.python_version()})
        mlflow.log_params({"seed": p["seed"], "long_threshold_min": params["features"]["long_threshold_min"],
                           "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te),
                           "pos_rate_train": round(float(y_tr.mean()), 5), "class_weighting": "balanced"})
        result = fit_and_score()                       # autolog пишет гиперпараметры и train-метрики
        mlflow.log_metric("threshold", result["threshold"])
        mlflow.log_metrics({f"val_{k}": v for k, v in result["val"].items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in result["test"].items()})
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="weights")
        mlflow.log_artifact(str(ROOT / "params.yaml"), artifact_path="config")
    return model, result


def main() -> None:
    params = load_params()
    df = read_parquet(PROCESSED_PATH)
    model, result = train(df, params)
    write_json({"threshold": round(result["threshold"], 5),
                **{f"val_{k}": round(v, 5) for k, v in result["val"].items()},
                **{f"test_{k}": round(v, 5) for k, v in result["test"].items()}},
               METRICS_DIR / "train.json")
    log.info("Baseline: test ROC-AUC=%.4f, F1=%.4f, RMSE(proba)=%.4f",
             result["test"]["roc_auc"], result["test"]["f1"], result["test"]["rmse_proba"])


if __name__ == "__main__":
    main()
