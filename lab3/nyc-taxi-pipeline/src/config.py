"""Общие настройки проекта: пути, чтение params.yaml, логирование."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PARAMS_FILE = ROOT / "params.yaml"

RAW_PATH = ROOT / "data" / "raw" / "taxi.parquet"
CLEAN_PATH = ROOT / "data" / "interim" / "taxi_clean.parquet"
PROCESSED_PATH = ROOT / "data" / "processed" / "dataset.parquet"
METRICS_DIR = ROOT / "metrics"


def load_params(path: Path | str = PARAMS_FILE) -> dict:
    """Читает params.yaml. Все параметры живут только там, а не в коде."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
