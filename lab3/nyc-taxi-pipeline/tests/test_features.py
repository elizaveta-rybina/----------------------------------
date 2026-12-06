import pytest

from src.clean import clean
from src.features import FEATURES, LEAKY_COLUMNS, TARGET, build_features
from tests.helpers import make_params, make_raw


def _prepared():
    p = make_params()
    cleaned, _ = clean(make_raw(), p["clean"])
    return cleaned, p


def test_columns_and_no_leakage():
    cleaned, p = _prepared()
    out = build_features(cleaned, p["features"])
    assert list(out.columns) == FEATURES + [TARGET]
    assert not set(LEAKY_COLUMNS) & set(out.columns)


def test_target_follows_threshold():
    cleaned, p = _prepared()
    out = build_features(cleaned, p["features"])
    expected = (cleaned["duration_min"] > p["features"]["long_threshold_min"]).astype(int).values
    assert (out[TARGET].values == expected).all()


def test_higher_threshold_gives_fewer_positives():
    cleaned, p = _prepared()
    low = build_features(cleaned, {"long_threshold_min": 20})[TARGET].sum()
    high = build_features(cleaned, {"long_threshold_min": 45})[TARGET].sum()
    assert high < low


def test_no_nans():
    cleaned, p = _prepared()
    assert not build_features(cleaned, p["features"]).isna().any().any()


def test_missing_input_column():
    cleaned, p = _prepared()
    with pytest.raises(KeyError):
        build_features(cleaned.drop(columns=["duration_min"]), p["features"])
