from src.clean import clean
from src.features import build_features
from src.validate import validate
from tests.helpers import make_params, make_raw


def _dataset():
    p = make_params()
    cleaned, _ = clean(make_raw(), p["clean"])
    return build_features(cleaned, p["features"]), p


def test_valid_dataset_passes():
    df, p = _dataset()
    failures, n = validate(df, p)
    assert failures == [] and n > 10


def test_negative_distance_blocked():
    df, p = _dataset()
    df.loc[df.index[0], "trip_distance"] = -1
    assert any(f["rule"] == "range:trip_distance" for f in validate(df, p)[0])


def test_leaky_column_blocked():
    df, p = _dataset()
    df["fare_amount"] = 10.0
    assert any(f["rule"] == "schema:no_leaky_columns" for f in validate(df, p)[0])


def test_missing_column_blocked():
    df, p = _dataset()
    failures, _ = validate(df.drop(columns=["hour"]), p)
    assert failures[0]["rule"] == "schema:required_columns"


def test_pos_rate_drift_blocked():
    df, p = _dataset()
    df["is_long"] = 1                                  # «дрейф» таргета
    assert any(f["rule"] == "target:pos_rate_in_range" for f in validate(df, p)[0])


def test_nulls_blocked():
    df, p = _dataset()
    df = df.astype({"trip_distance": "float64"})
    df.loc[df.index[:3], "trip_distance"] = float("nan")
    assert any(f["rule"] == "completeness:trip_distance" for f in validate(df, p)[0])
