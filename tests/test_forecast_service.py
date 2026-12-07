
import numpy as np
import pandas as pd
import pytest

from backend.services.forecast_service import (
    load_forecast_artifacts,
    forecast_demand,
    get_forecast_summary,
    validate_horizon,
)

from ml.features import FEATURE_COLUMNS

from config.ml_config import DATE_COLUMN


def test_model_artifact_loading():

    artifact, metadata = load_forecast_artifacts()

    assert "model" in artifact

    assert "history" in artifact

    assert artifact["feature_columns"] == FEATURE_COLUMNS

    assert metadata["historical_demo"] is True


def test_forecast_horizon():

    forecast, _ = forecast_demand(
        horizon=30
    )

    assert len(forecast) == 30


def test_forecast_non_negative():

    forecast, _ = forecast_demand(
        horizon=7
    )

    assert np.isfinite(
        forecast["predicted_orders"]
    ).all()

    assert (
        forecast["predicted_orders"] >= 0
    ).all()


def test_forecast_start_date():

    forecast, metadata = forecast_demand(
        horizon=7
    )

    expected_start = (

        pd.Timestamp(metadata["training_end"])

        + pd.Timedelta(days=1)
    )

    assert (
        forecast[DATE_COLUMN].min()
        == expected_start
    )


def test_forecast_continuity():

    forecast, _ = forecast_demand(
        horizon=30
    )

    differences = forecast[
        DATE_COLUMN
    ].diff().dropna()

    assert differences.eq(
        pd.Timedelta(days=1)
    ).all()


def test_prediction_interval_bounds():

    forecast, _ = forecast_demand(
        horizon=7
    )

    assert (
        forecast["lower_bound"] >= 0
    ).all()

    assert (

        forecast["upper_bound"]

        >= forecast["lower_bound"]

    ).all()


def test_invalid_horizon():

    for horizon in [0, -1, 31, 7.5, True]:

        with pytest.raises(ValueError):

            validate_horizon(horizon)


def test_seasonal_naive_fallback():

    forecast, _ = forecast_demand(
        horizon=14,
        method="seasonal_naive"
    )

    assert len(forecast) == 14

    np.testing.assert_allclose(

        forecast["predicted_orders"].iloc[:7],

        forecast["predicted_orders"].iloc[7:]
    )

    assert "lower_bound" not in forecast.columns


def test_forecast_summary():

    summary = get_forecast_summary(
        horizon=7
    )

    assert summary["status"] == "success"

    assert summary["historical_demo"] is True

    assert summary["horizon_days"] == 7

    assert len(summary["daily_forecast"]) == 7

    assert summary["total_predicted_orders"] >= 0

    assert summary["reliability_status"] == "caution"


def test_invalid_forecast_method():

    with pytest.raises(ValueError):

        forecast_demand(
            horizon=7,
            method="invalid"
        )
