"""Стадия 3. Формирование признаков и целевой переменной (is_long)."""
from __future__ import annotations

import pandas as pd

from src.config import CLEAN_PATH, METRICS_DIR, PROCESSED_PATH, get_logger, load_params
from src.io_utils import read_parquet, write_json, write_parquet

log = get_logger("features")

TARGET = "is_long"
FEATURES = [
    "VendorID", "passenger_count", "RatecodeID", "PULocationID", "DOLocationID",
    "trip_distance", "hour", "dow", "is_weekend",
]

# Столбцы, известные только ПОСЛЕ поездки: в модель попадать не должны (утечка таргета, см. ЛР №1).
LEAKY_COLUMNS = [
    "tpep_dropoff_datetime", "duration_min", "fare_amount", "total_amount",
    "tip_amount", "tolls_amount", "payment_type",
]


def build_features(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Чистая функция. Возвращает только признаки, доступные при посадке, и таргет."""
    for col in ("tpep_pickup_datetime", "duration_min", "trip_distance"):
        if col not in df.columns:
            raise KeyError(f"Для построения признаков нужен столбец {col}")

    out = pd.DataFrame(index=df.index)
    pickup = df["tpep_pickup_datetime"]
    out["VendorID"] = df["VendorID"].astype("int64")
    out["passenger_count"] = df["passenger_count"].astype("int64")
    out["RatecodeID"] = df["RatecodeID"].astype("int64")
    out["PULocationID"] = df["PULocationID"].astype("int64")
    out["DOLocationID"] = df["DOLocationID"].astype("int64")
    out["trip_distance"] = df["trip_distance"].astype("float64")
    out["hour"] = pickup.dt.hour.astype("int64")
    out["dow"] = pickup.dt.day_of_week.astype("int64")
    out["is_weekend"] = (out["dow"] >= 5).astype("int64")
    out[TARGET] = (df["duration_min"] > p["long_threshold_min"]).astype("int64")
    return out[FEATURES + [TARGET]].reset_index(drop=True)


def main() -> None:
    params = load_params()["features"]
    df = read_parquet(CLEAN_PATH)
    out = build_features(df, params)
    write_parquet(out, PROCESSED_PATH)
    pos_rate = float(out[TARGET].mean())
    write_json({"rows": int(len(out)), "n_features": len(FEATURES),
                "long_threshold_min": params["long_threshold_min"],
                "pos_rate": round(pos_rate, 5)}, METRICS_DIR / "features.json")
    log.info("Признаки: %d строк, доля класса 1 = %.2f%%", len(out), pos_rate * 100)


if __name__ == "__main__":
    main()
