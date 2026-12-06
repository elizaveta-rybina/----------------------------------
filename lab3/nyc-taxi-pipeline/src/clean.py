"""Стадия 2. Очистка по доменным правилам (выводы EDA из ЛР №1 и контракт из ЛР №2)."""
from __future__ import annotations

from typing import Callable

import pandas as pd

from src.config import CLEAN_PATH, METRICS_DIR, RAW_PATH, get_logger, load_params
from src.io_utils import read_parquet, write_json, write_parquet

log = get_logger("clean")

REQUIRED_COLUMNS = [
    "VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count",
    "trip_distance", "RatecodeID", "PULocationID", "DOLocationID", "payment_type",
    "fare_amount", "total_amount",
]

KEY_NOT_NULL = [
    "tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID",
    "trip_distance", "fare_amount", "total_amount", "passenger_count", "RatecodeID",
]

DUP_SUBSET = ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime",
              "PULocationID", "DOLocationID", "fare_amount"]


def _rules(p: dict) -> list[tuple[str, Callable[[pd.DataFrame], pd.Series]]]:
    """Правила в порядке применения: (имя, функция -> булева маска «строку оставить»)."""
    return [
        ("duplicates", lambda d: ~d.duplicated(subset=DUP_SUBSET, keep="first")),
        ("nulls_in_key_columns", lambda d: d[KEY_NOT_NULL].notna().all(axis=1)),
        ("pickup_outside_month", lambda d: d["pickup_ym"] == p["year_month"]),
        ("duration_out_of_range", lambda d: d["duration_min"].between(p["min_duration_min"], p["max_duration_min"])),
        ("passengers_out_of_range", lambda d: d["passenger_count"].between(p["min_passengers"], p["max_passengers"])),
        ("distance_out_of_range", lambda d: d["trip_distance"].between(p["min_distance"], p["max_distance"])),
        ("fare_out_of_range", lambda d: d["fare_amount"].between(p["min_fare"], p["max_fare"])),
        ("total_out_of_range", lambda d: d["total_amount"].between(p["min_total"], p["max_total"])),
        ("invalid_categories", lambda d: d["RatecodeID"].isin(p["valid_ratecodes"])
                                         & d["payment_type"].isin(p["valid_payment_types"])
                                         & d["VendorID"].isin(p["valid_vendors"])),
        ("zone_out_of_range", lambda d: d["PULocationID"].between(p["zone_min"], p["zone_max"])
                                         & d["DOLocationID"].between(p["zone_min"], p["zone_max"])),
    ]


def clean(df: pd.DataFrame, p: dict) -> tuple[pd.DataFrame, dict]:
    """Чистая функция: на входе DataFrame и параметры, на выходе очищенный DataFrame и журнал.

    Каждое правило применяется последовательно; журнал хранит число строк, удалённых именно им.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"В исходных данных нет обязательных столбцов: {missing}")

    d = df.copy()
    d["duration_min"] = (d["tpep_dropoff_datetime"] - d["tpep_pickup_datetime"]).dt.total_seconds() / 60
    d["pickup_ym"] = d["tpep_pickup_datetime"].dt.year * 100 + d["tpep_pickup_datetime"].dt.month

    removed: dict[str, int] = {}
    for name, rule in _rules(p):
        before = len(d)
        d = d[rule(d)]
        removed[name] = before - len(d)

    d = d.drop(columns=["pickup_ym"]).reset_index(drop=True)
    report = {
        "rows_in": int(len(df)),
        "rows_out": int(len(d)),
        "removed_pct": round((1 - len(d) / max(len(df), 1)) * 100, 3),
        "removed_by_rule": removed,
    }
    return d, report


def main() -> None:
    params = load_params()["clean"]
    df = read_parquet(RAW_PATH)
    out, report = clean(df, params)
    write_parquet(out, CLEAN_PATH)
    write_json(report, METRICS_DIR / "clean.json")
    log.info("Очистка: %d -> %d строк (удалено %.2f%%)", report["rows_in"], report["rows_out"], report["removed_pct"])
    for rule, n in report["removed_by_rule"].items():
        log.info("  %-26s %d", rule, n)


if __name__ == "__main__":
    main()
