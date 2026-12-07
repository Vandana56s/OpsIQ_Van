
import numpy as np
import pandas as pd
import pytest

from ml.final_evaluation import (
    split_final_holdout,
    analyze_residuals,
    calculate_interval_coverage,
)

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
)


@pytest.fixture
def history():

    return pd.DataFrame({

        DATE_COLUMN: pd.date_range(
            "2017-02-01",
            periods=100,
            freq="D"
        ),

        TARGET_COLUMN: np.arange(
            100, 200
        )
    })


def test_holdout_size(history):

    train, test = split_final_holdout(
        history,
        horizon=30
    )

    assert len(train) == 70

    assert len(test) == 30


def test_holdout_no_overlap(history):

    train, test = split_final_holdout(
        history
    )

    assert (
        train[DATE_COLUMN].max()
        < test[DATE_COLUMN].min()
    )


def test_holdout_continuity(history):

    train, test = split_final_holdout(
        history
    )

    assert (

        test[DATE_COLUMN].min()

        - train[DATE_COLUMN].max()

        == pd.Timedelta(days=1)
    )


def test_invalid_holdout(history):

    with pytest.raises(ValueError):

        split_final_holdout(
            history,
            horizon=100
        )


def test_residual_calculation():

    comparison = pd.DataFrame({

        DATE_COLUMN: pd.date_range(
            "2018-01-01",
            periods=3
        ),

        TARGET_COLUMN: [100, 200, 300],

        "predicted_orders": [90, 220, 300]
    })

    residuals, summary = analyze_residuals(
        comparison
    )

    np.testing.assert_allclose(
        residuals["residual"],
        [10, -20, 0]
    )

    assert summary["underforecast_days"] == 1

    assert summary["overforecast_days"] == 1

    assert summary["exact_forecast_days"] == 1


def test_interval_coverage():

    comparison = pd.DataFrame({

        TARGET_COLUMN: [100, 200, 300, 400],

        "lower_bound": [80, 180, 280, 300],

        "upper_bound": [120, 220, 320, 350]
    })

    result = calculate_interval_coverage(
        comparison
    )

    assert result["actual_coverage_pct"] == 75.0

    assert result["covered_days"] == 3

    assert result["total_days"] == 4


def test_interval_boundary_inclusion():

    comparison = pd.DataFrame({

        TARGET_COLUMN: [80, 120],

        "lower_bound": [80, 80],

        "upper_bound": [120, 120]
    })

    result = calculate_interval_coverage(
        comparison
    )

    assert result["actual_coverage_pct"] == 100.0
