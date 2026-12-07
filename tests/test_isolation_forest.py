
import numpy as np
import pandas as pd
import pytest

from ml.isolation_forest import (
    ISOLATION_FEATURES,
    build_isolation_features,
    detect_isolation_anomalies,
)

from config.anomaly_config import (
    MONITORED_METRICS,
)


@pytest.fixture
def sample_features():

    rng = np.random.default_rng(42)

    dates = pd.date_range(
        "2017-02-01",
        periods=100,
        freq="D"
    )

    df = pd.DataFrame({
        "demand_date": dates
    })

    for feature in ISOLATION_FEATURES:

        df[feature] = rng.normal(
            0,
            1,
            len(dates)
        )

    df["features_available"] = True

    return df


def run_detector(df):

    return detect_isolation_anomalies(

        df,

        min_train_days=40,

        train_window=60,

        refit_interval=20
    )


def test_output_length(sample_features):

    result = run_detector(sample_features)

    assert len(result) == len(sample_features)


def test_insufficient_history(sample_features):

    result = run_detector(sample_features)

    assert not result.loc[:39, "is_scorable"].any()

    assert result.loc[40, "is_scorable"]


def test_historical_training_only(sample_features):

    result = run_detector(sample_features)

    scored = result[
        result["is_scorable"]
    ]

    assert (

        scored["training_end"]

        < scored["demand_date"]

    ).all()


def test_future_data_leakage(sample_features):

    original = run_detector(sample_features)

    modified = sample_features.copy()

    modified.loc[81:, ISOLATION_FEATURES] = 999

    changed = run_detector(modified)

    np.testing.assert_allclose(

        original.loc[:80, "anomaly_score"],

        changed.loc[:80, "anomaly_score"],

        equal_nan=True
    )


def test_missing_features(sample_features):

    sample_features.loc[
        75,
        ISOLATION_FEATURES[0]
    ] = np.nan

    sample_features.loc[
        75,
        "features_available"
    ] = False

    result = run_detector(sample_features)

    assert not result.loc[75, "is_scorable"]

    assert not result.loc[75, "is_anomaly"]


def test_decision_score_consistency(sample_features):

    result = run_detector(sample_features)

    scored = result[
        result["is_scorable"]
    ]

    assert (

        scored["is_anomaly"]

        == (scored["decision_score"] < 0)

    ).all()


def test_extreme_observation(sample_features):

    sample_features.loc[
        99,
        ISOLATION_FEATURES
    ] = 100.0

    result = run_detector(sample_features)

    assert result.loc[99, "is_scorable"]

    normal_median = result.loc[
        40:98,
        "anomaly_score"
    ].median()

    assert (

        result.loc[99, "anomaly_score"]

        > normal_median
    )


def test_invalid_contamination(sample_features):

    with pytest.raises(ValueError):

        detect_isolation_anomalies(

            sample_features,

            contamination=0
        )


def test_invalid_training_window(sample_features):

    with pytest.raises(ValueError):

        detect_isolation_anomalies(

            sample_features,

            min_train_days=100,

            train_window=50
        )


def test_feature_generation():

    rng = np.random.default_rng(42)

    df = pd.DataFrame({

        "demand_date": pd.date_range(

            "2017-02-01",

            periods=100,

            freq="D"
        )
    })

    for metric in MONITORED_METRICS:

        df[metric] = rng.uniform(
            50,
            150,
            len(df)
        )

    features = build_isolation_features(df)

    assert len(features) == len(df)

    assert set(ISOLATION_FEATURES).issubset(
        features.columns
    )

    assert not features.loc[
        :27,
        "features_available"
    ].any()
