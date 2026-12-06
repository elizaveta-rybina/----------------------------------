"""Стадия 4. «Ворота качества»: проверка контракта данных. При нарушении завершается с кодом 1,
и DVC останавливает пайплайн (некорректная выборка не доходит до обучения)."""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from src.config import METRICS_DIR, PROCESSED_PATH, get_logger, load_params
from src.features import FEATURES, LEAKY_COLUMNS, TARGET
from src.io_utils import read_parquet, write_json

log = get_logger("validate")


def validate(df: pd.DataFrame, params: dict) -> tuple[list[dict], int]:
    """Возвращает (список нарушений, число выполненных проверок). Границы берутся из params.yaml."""
    c, v = params["clean"], params["validate"]
    failures: list[dict] = []
    n_checks = 0

    def check(ok: bool, rule: str, detail: str = "") -> None:
        nonlocal n_checks
        n_checks += 1
        if not ok:
            failures.append({"rule": rule, "detail": detail})

    # --- схема ---
    expected = FEATURES + [TARGET]
    missing = [col for col in expected if col not in df.columns]
    check(not missing, "schema:required_columns", f"отсутствуют: {missing}")
    leaky = [col for col in LEAKY_COLUMNS if col in df.columns]
    check(not leaky, "schema:no_leaky_columns", f"утечка таргета, столбцы: {leaky}")
    if missing:           # дальнейшие проверки невозможны
        return failures, n_checks

    # --- объём ---
    check(len(df) >= v["min_rows"], "volume:min_rows", f"{len(df)} < {v['min_rows']}")

    # --- полнота ---
    for col in expected:
        n_null = int(df[col].isna().sum())
        check(n_null == 0, f"completeness:{col}", f"пропусков: {n_null}")

    # --- диапазоны ---
    ranges = {
        "passenger_count": (c["min_passengers"], c["max_passengers"]),
        "trip_distance": (c["min_distance"], c["max_distance"]),
        "PULocationID": (c["zone_min"], c["zone_max"]),
        "DOLocationID": (c["zone_min"], c["zone_max"]),
        "hour": (0, 23),
        "dow": (0, 6),
    }
    for col, (lo, hi) in ranges.items():
        bad = int((~df[col].between(lo, hi)).sum())
        check(bad == 0, f"range:{col}", f"вне [{lo}, {hi}]: {bad} строк")

    # --- допустимые множества ---
    sets = {"VendorID": c["valid_vendors"], "RatecodeID": c["valid_ratecodes"], TARGET: [0, 1],
            "is_weekend": [0, 1]}
    for col, allowed in sets.items():
        bad = int((~df[col].isin(allowed)).sum())
        check(bad == 0, f"set:{col}", f"вне {allowed}: {bad} строк")

    # --- целевая переменная (дисбаланс классов) ---
    pos_rate = float(df[TARGET].mean()) if len(df) else float("nan")
    check(v["min_pos_rate"] <= pos_rate <= v["max_pos_rate"], "target:pos_rate_in_range",
          f"доля класса 1 = {pos_rate:.4f}, допустимо [{v['min_pos_rate']}, {v['max_pos_rate']}]")
    return failures, n_checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(PROCESSED_PATH), help="проверяемый parquet")
    parser.add_argument("--metrics-out", default=str(METRICS_DIR / "validation.json"),
                        help="куда записать метрики проверки")
    args = parser.parse_args()

    params = load_params()
    df = read_parquet(args.input)
    failures, n_checks = validate(df, params)

    write_json({"passed": int(not failures), "n_checks": n_checks, "n_failures": len(failures)},
               args.metrics_out)

    if failures:
        log.error("ВЫБОРКА ЗАБЛОКИРОВАНА: нарушено %d из %d проверок", len(failures), n_checks)
        for f in failures:
            log.error("  ✗ %s — %s", f["rule"], f["detail"])
        sys.exit(1)
    log.info("Выборка ПРОПУЩЕНА: выполнены все %d проверок", n_checks)


if __name__ == "__main__":
    main()
