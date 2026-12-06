"""Синтетические данные для юнит-тестов (без сети и без реального датасета)."""
import numpy as np
import pandas as pd

from src.config import load_params


def make_params() -> dict:
    p = load_params()
    p["validate"]["min_rows"] = 100   # тестовые выборки небольшие
    return p


def make_raw(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Корректные поездки января 2023; ~8% из них длиннее 30 минут."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2023-01-02")
    pickup = start + pd.to_timedelta(rng.integers(0, 28 * 24 * 3600, n), unit="s")
    dur = 5 + rng.exponential(10, n)                    # минуты
    dur = np.clip(dur, 2, 120)
    dist = np.round(dur * rng.uniform(0.15, 0.3, n), 2)
    fare = np.round(3 + dist * 2.5, 2)
    return pd.DataFrame({
        "VendorID": rng.integers(1, 3, n),
        "tpep_pickup_datetime": pickup,
        "tpep_dropoff_datetime": pickup + pd.to_timedelta(dur, unit="m"),
        "passenger_count": rng.integers(1, 4, n).astype(float),
        "trip_distance": dist,
        "RatecodeID": np.ones(n),
        "PULocationID": rng.integers(1, 266, n),
        "DOLocationID": rng.integers(1, 266, n),
        "payment_type": rng.integers(1, 3, n),
        "fare_amount": fare,
        "tip_amount": np.round(fare * 0.1, 2),
        "total_amount": np.round(fare + 3, 2),
    })
