
import numpy as np
import pandas as pd
import pytest

from ml.forecast_engine import generate_forecast

from ml.model_selection import (
    evaluate_predictions,
    create_candidates,
    create_leaderboard,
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
            periods=90,
            freq="D"
        ),

        TARGET_COLUMN: np.arange(
            100, 190
        )
    })


def test_baseline_engine(history):

    specification = {
        "type": "baseline",
        "model": "naive"
    }

    forecast = generate_forecast(
        history,
        specification,
        horizon=30
    )

    assert len(forecast) == 30

    assert (
        forecast["predicted_orders"] == 189
    ).all()


def test_seasonal_engine(history):

    specification = {
        "type": "seasonal_average",
        "weeks": 4
    }

    forecast = generate_forecast(
        history,
        specification,
        horizon=30
    )

    assert len(forecast) == 30

    assert (
        forecast["predicted_orders"].iloc[0]
        == forecast["predicted_orders"].iloc[7]
    )


def test_ml_engine(history):

    specification = {
        "type": "ml",
        "model": "ridge",
        "params": {"alpha": 100.0}
    }

    forecast = generate_forecast(
        history,
        specification,
        horizon=30
    )

    assert len(forecast) == 30

    assert np.isfinite(
        forecast["predicted_orders"]
    ).all()

    assert (
        forecast["predicted_orders"] >= 0
    ).all()


def test_ensemble_engine(history):

    seasonal_spec = {
        "type": "seasonal_average",
        "weeks": 4
    }

    ml_spec = {
        "type": "ml",
        "model": "ridge",
        "params": {"alpha": 100.0}
    }

    specification = {
        "type": "ensemble",
        "seasonal": seasonal_spec,
        "ml": ml_spec,
        "weight": 0.75
    }

    forecast = generate_forecast(
        history,
        specification,
        horizon=7
    )

    seasonal = generate_forecast(
        history,
        seasonal_spec,
        horizon=7
    )

    ml = generate_forecast(
        history,
        ml_spec,
        horizon=7
    )

    expected = (
        0.75 * seasonal["predicted_orders"]
        + 0.25 * ml["predicted_orders"]
    )

    np.testing.assert_allclose(
        forecast["predicted_orders"],
        expected
    )


def test_unknown_model_type(history):

    with pytest.raises(
        ValueError,
        match="Unknown model type"
    ):

        generate_forecast(
            history,
            {"type": "invalid"}
        )


def test_forecast_date_alignment(history):

    actual = history.tail(7).copy()

    forecast = actual.rename(
        columns={
            TARGET_COLUMN: "predicted_orders"
        }
    )

    forecast = forecast.iloc[::-1]

    metrics, comparison = evaluate_predictions(
        actual,
        forecast
    )

    assert metrics["mae"] == 0

    assert len(comparison) == 7


def test_forecast_date_mismatch(history):

    actual = history.tail(7).copy()

    forecast = actual.rename(
        columns={
            TARGET_COLUMN: "predicted_orders"
        }
    )

    forecast[DATE_COLUMN] += pd.Timedelta(
        days=1
    )

    with pytest.raises(
        ValueError,
        match="dates"
    ):

        evaluate_predictions(
            actual,
            forecast
        )


def test_candidate_count():

    parameters = {
        "ridge": {
            "params": {"alpha": 100.0}
        },
        "random_forest": {
            "params": {"max_depth": 4}
        },
        "xgboost": {
            "params": {"max_depth": 3}
        }
    }

    candidates = create_candidates(parameters)

    assert len(candidates) == 12


def test_leaderboard_ranking():

    results = []

    for model, mae in [
        ("model_a", 20),
        ("model_b", 10)
    ]:

        for fold in range(1, 4):

            results.append({
                "model": model,
                "fold": fold,
                "mae": mae,
                "rmse": mae,
                "mape": mae,
                "wape": mae,
                "bias": 0
            })

    leaderboard = create_leaderboard(results)

    assert leaderboard.iloc[0]["model"] == (
        "model_b"
    )

    assert leaderboard.iloc[0]["rank"] == 1
