import pandas as pd
import pytest

from src.clean import clean
from tests.helpers import make_params, make_raw


def test_clean_keeps_valid_rows():
    df = make_raw()
    out, rep = clean(df, make_params()["clean"])
    assert rep["rows_out"] == len(out) > 0.95 * len(df)
    assert "duration_min" in out.columns


def test_clean_removes_each_kind_of_garbage():
    df = make_raw()
    bad = df.iloc[:6].copy()
    bad.loc[bad.index[0], "fare_amount"] = -5                 # отрицательная сумма
    bad.loc[bad.index[1], "trip_distance"] = 0                # нулевое расстояние
    bad.loc[bad.index[2], "passenger_count"] = 0              # 0 пассажиров
    bad.loc[bad.index[3], "RatecodeID"] = 99                  # грязная категория
    bad.loc[bad.index[4], "tpep_pickup_datetime"] = pd.Timestamp("2022-12-31 23:00")
    bad.loc[bad.index[5], "passenger_count"] = float("nan")   # пропуск
    bad["VendorID"] = 1
    bad["tpep_dropoff_datetime"] = bad["tpep_pickup_datetime"] + pd.Timedelta(minutes=10)
    bad.loc[bad.index[4], "tpep_pickup_datetime"] = pd.Timestamp("2022-12-31 23:00")
    bad.loc[bad.index[4], "tpep_dropoff_datetime"] = pd.Timestamp("2022-12-31 23:10")
    good = make_raw(200, seed=5)
    out, rep = clean(pd.concat([good, bad], ignore_index=True), make_params()["clean"])
    assert rep["rows_in"] - rep["rows_out"] >= 6
    assert rep["removed_by_rule"]["fare_out_of_range"] >= 1
    assert rep["removed_by_rule"]["distance_out_of_range"] >= 1
    assert rep["removed_by_rule"]["invalid_categories"] >= 1


def test_clean_removes_duplicates():
    df = make_raw(300)
    dup = pd.concat([df, df.iloc[:20]], ignore_index=True)
    _, rep = clean(dup, make_params()["clean"])
    assert rep["removed_by_rule"]["duplicates"] == 20


def test_clean_is_deterministic():
    df = make_raw()
    a, _ = clean(df, make_params()["clean"])
    b, _ = clean(df, make_params()["clean"])
    pd.testing.assert_frame_equal(a, b)


def test_clean_raises_on_missing_columns():
    with pytest.raises(KeyError):
        clean(make_raw().drop(columns=["fare_amount"]), make_params()["clean"])
