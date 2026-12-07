
import numpy as np
import pandas as pd
import pytest

from ml.features import (
    build_features,
    build_next_day_features,
    add_calendar_features,
    FEATURE_COLUMNS,
)

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    MAX_LOOKBACK,
)


@pytest.fixture
def sample_history():

    return pd.DataFrame({
        DATE_COLUMN: pd.date_range(
            start="2017-02-01",
            periods=60,
            freq="D"
        ),

        TARGET_COLUMN: np.arange(
            1, 61
        )
    })


def test_lag_features(sample_history):

    features = build_features(
        sample_history,
        drop_missing=False
    )

    row = features.iloc[30]

    assert row["lag_1"] == 30

    assert row["lag_7"] == 24

    assert row["lag_28"] == 3


def test_rolling_mean(sample_history):

    features = build_features(
        sample_history,
        drop_missing=False
    )

    expected_mean = np.mean(
        np.arange(24, 31)
    )

    actual_mean = (
        features.iloc[30]["rolling_mean_7"]
    )

    assert np.isclose(
        actual_mean,
        expected_mean
    )


def test_current_target_leakage(
    sample_history
):

    original = build_features(
        sample_history,
        drop_missing=False
    )

    modified_history = sample_history.copy()

    modified_history.loc[
        30, TARGET_COLUMN
    ] = 999999

    modified = build_features(
        modified_history,
        drop_missing=False
    )

    pd.testing.assert_series_equal(
        original.loc[30, FEATURE_COLUMNS],
        modified.loc[30, FEATURE_COLUMNS]
    )


def test_future_data_leakage(
    sample_history
):

    original = build_features(
        sample_history,
        drop_missing=False
    )

    modified_history = sample_history.copy()

    modified_history.loc[
        31:, TARGET_COLUMN
    ] = 999999

    modified = build_features(
        modified_history,
        drop_missing=False
    )

    pd.testing.assert_frame_equal(
        original.loc[:30, FEATURE_COLUMNS],
        modified.loc[:30, FEATURE_COLUMNS]
    )


def test_warmup_rows(sample_history):

    features = build_features(
        sample_history
    )

    assert len(features) == (
        len(sample_history) - MAX_LOOKBACK
    )


def test_no_missing_features(
    sample_history
):

    features = build_features(
        sample_history
    )

    assert not features[
        FEATURE_COLUMNS
    ].isna().any().any()


def test_black_friday_feature():

    df = pd.DataFrame({
        DATE_COLUMN: pd.to_datetime([
            "2017-11-23",
            "2017-11-24",
            "2017-11-25",
            "2017-11-26",
            "2017-11-27"
        ])
    })

    result = add_calendar_features(df)

    assert result[
        "is_black_friday"
    ].tolist() == [0, 1, 0, 0, 0]

    assert result[
        "is_black_friday_weekend"
    ].tolist() == [0, 0, 1, 1, 0]

    assert result[
        "is_cyber_monday"
    ].tolist() == [0, 0, 0, 0, 1]


def test_next_day_features(
    sample_history
):

    features = build_next_day_features(
        sample_history
    )

    assert features.shape == (
        1, len(FEATURE_COLUMNS)
    )

    assert features.iloc[0]["lag_1"] == 60

    assert features.iloc[0]["lag_7"] == 54

    assert features.iloc[0]["lag_28"] == 33

    assert not features.isna().any().any()


def test_training_inference_consistency(
    sample_history
):

    training_features = build_features(
        sample_history,
        drop_missing=False
    )

    expected = training_features.iloc[
        [-1]
    ][FEATURE_COLUMNS]

    history = sample_history.iloc[:-1]

    actual = build_next_day_features(
        history
    )

    np.testing.assert_allclose(
        expected.to_numpy(dtype=float),
        actual.to_numpy(dtype=float)
    )


def test_missing_calendar_date(
    sample_history
):

    broken_history = sample_history.drop(
        index=30
    )

    with pytest.raises(
        ValueError,
        match="continuous"
    ):

        build_features(broken_history)
