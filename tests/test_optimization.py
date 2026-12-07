
import numpy as np
import pandas as pd
import pytest

from ml.baselines import (
    forecast_seasonal_average,
    forecast_baseline,
)

from ml.ensemble import combine_forecasts

from ml.models import create_model

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
)


@pytest.fixture
def history():

    return pd.DataFrame({

        DATE_COLUMN: pd.date_range(
            "2017-02-01",
            periods=28,
            freq="D"
        ),

        TARGET_COLUMN: np.arange(
            1, 29
        )
    })


def test_seasonal_average(history):

    forecast = forecast_seasonal_average(
        history,
        horizon=14,
        weeks=4
    )

    expected = np.arange(
        11.5, 18.5
    ).tolist() * 2

    np.testing.assert_allclose(
        forecast["predicted_orders"],
        expected
    )


def test_single_week_seasonal_average(
    history
):

    average = forecast_seasonal_average(
        history,
        horizon=30,
        weeks=1
    )

    naive = forecast_baseline(
        history,
        model_name="seasonal_naive",
        horizon=30
    )

    pd.testing.assert_frame_equal(
        average,
        naive
    )


def test_insufficient_history(history):

    with pytest.raises(
        ValueError,
        match="Insufficient"
    ):

        forecast_seasonal_average(
            history,
            weeks=5
        )


def test_custom_model_parameters():

    model = create_model(
        "xgboost",
        {
            "max_depth": 2,
            "n_estimators": 100
        }
    )

    params = model.get_params()

    assert params["max_depth"] == 2

    assert params["n_estimators"] == 100

    assert params["n_jobs"] == 2


def test_ensemble_forecast(history):

    seasonal = forecast_baseline(
        history,
        "seasonal_naive",
        horizon=7
    )

    ml = seasonal.copy()

    ml["predicted_orders"] += 20

    result = combine_forecasts(
        seasonal,
        ml,
        seasonal_weight=0.75
    )

    np.testing.assert_allclose(
        result["predicted_orders"],
        seasonal["predicted_orders"] + 5
    )


def test_invalid_ensemble_weight(history):

    forecast = forecast_baseline(
        history,
        "naive",
        horizon=7
    )

    with pytest.raises(ValueError):

        combine_forecasts(
            forecast,
            forecast,
            seasonal_weight=1.5
        )


def test_ensemble_date_mismatch(history):

    forecast = forecast_baseline(
        history,
        "naive",
        horizon=7
    )

    modified = forecast.copy()

    modified[DATE_COLUMN] += pd.Timedelta(
        days=1
    )

    with pytest.raises(
        ValueError,
        match="dates"
    ):

        combine_forecasts(
            forecast,
            modified
        )
