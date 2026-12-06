"""Стадия 1. Загрузка сырых данных NYC Yellow Taxi и воспроизводимая подвыборка."""
from __future__ import annotations

import argparse
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import RAW_PATH, get_logger, load_params
from src.io_utils import write_parquet

log = get_logger("download")


def fetch(url: str, retries: int = 3) -> pd.DataFrame:
    """Скачивает parquet по URL (с повторными попытками) и читает его."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / "data.parquet"
                urllib.request.urlretrieve(url, local)
                return pd.read_parquet(local)
        except Exception as e:  # сетевые сбои
            last_err = e
            log.warning("Попытка %d/%d не удалась: %s", attempt, retries, e)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Не удалось скачать {url}") from last_err


def subsample(df: pd.DataFrame, sample_n: int | None, seed: int) -> pd.DataFrame:
    """Детерминированная подвыборка: одинаковый seed -> одинаковые строки."""
    if sample_n and sample_n < len(df):
        df = df.sample(sample_n, random_state=seed)
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=None, help="переопределить URL из params.yaml")
    args = parser.parse_args()

    p = load_params()["data"]
    url = args.url or p["url"]
    log.info("Загрузка %s", url)
    df = subsample(fetch(url), p["sample_n"], p["seed"])
    write_parquet(df, RAW_PATH)
    log.info("Сохранено %d строк -> %s", len(df), RAW_PATH)


if __name__ == "__main__":
    main()
