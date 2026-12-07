
import numpy as np
import pandas as pd
import pytest

from ml.anomaly_detection import (
    detect_statistical_anomalies,
)


@pytest.fixture
def sample_data():

    dates = pd.date_range(
        "2017-02-06",
        periods=84,
        freq="D"
    )

    values = [

        100 + (i % 7) * 10 + (i // 7) % 5

        for i in range(len(dates))
    ]

    return pd.DataFrame({

        "demand_date": dates,

        "total_orders": np.array(
            values,
            dtype=float
        )
    })


def test_anomaly_spike(sample_data):

    sample_data.loc[77, "total_orders"] = 500

    result = detect_statistical_anomalies(
        sample_data,
        "total_orders"
    )

    assert result.loc[77, "is_anomaly"]

    assert result.loc[77, "direction"] == "spike"


def test_anomaly_drop(sample_data):

    sample_data.loc[77, "total_orders"] = 10

    result = detect_statistical_anomalies(
        sample_data,
        "total_orders"
    )

    assert result.loc[77, "is_anomaly"]

    assert result.loc[77, "direction"] == "drop"


def test_current_value_leakage(sample_data):

    original = detect_statistical_anomalies(
        sample_data,
        "total_orders"
    )

    modified = sample_data.copy()

    modified.loc[77, "total_orders"] = 999

    changed = detect_statistical_anomalies(
        modified,
        "total_orders"
    )

    assert (

        original.loc[77, "expected_value"]

        == changed.loc[77, "expected_value"]
    )


def test_future_value_leakage(sample_data):

    original = detect_statistical_anomalies(
        sample_data,
        "total_orders"
    )

    modified = sample_data.copy()

    modified.loc[78:, "total_orders"] = 999

    changed = detect_statistical_anomalies(
        modified,
        "total_orders"
    )

    pd.testing.assert_series_equal(

        original.loc[:77, "expected_value"],

        changed.loc[:77, "expected_value"]
    )


def test_weekday_baseline(sample_data):

    result = detect_statistical_anomalies(
        sample_data,
        "total_orders"
    )

    historical_mondays = sample_data.loc[

        [21, 28, 35, 42, 49, 56, 63, 70],

        "total_orders"
    ]

    expected = historical_mondays.mean()

    assert np.isclose(

        result.loc[77, "expected_value"],

        expected
    )


def test_insufficient_history(sample_data):

    result = detect_statistical_anomalies(
        sample_data,
        "total_orders"
    )

    assert not result.loc[:27, "is_scorable"].any()


def test_zero_variance(sample_data):

    sample_data["total_orders"] = 100.0

    result = detect_statistical_anomalies(
        sample_data,
        "total_orders"
    )

    assert not result["is_scorable"].any()

    assert not result["is_anomaly"].any()


def test_invalid_metric(sample_data):

    with pytest.raises(ValueError):

        detect_statistical_anomalies(
            sample_data,
            "invalid_metric"
        )


def test_invalid_threshold(sample_data):

    with pytest.raises(ValueError):

        detect_statistical_anomalies(
            sample_data,
            "total_orders",
            threshold=0
        )


def test_missing_observation(sample_data):

    sample_data.loc[77, "total_orders"] = np.nan

    result = detect_statistical_anomalies(
        sample_data,
        "total_orders"
    )

    assert not result.loc[77, "is_scorable"]

    assert not result.loc[77, "is_anomaly"]
