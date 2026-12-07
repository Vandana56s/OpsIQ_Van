
import numpy as np
import pandas as pd
import pytest

from ml.evaluate import calculate_metrics

from ml.baselines import forecast_baseline

from ml.backtesting import (
    create_validation_folds
)

from ml.predict import recursive_forecast

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    TEST_DAYS,
)


@pytest.fixture
def history():

    return pd.DataFrame({
        DATE_COLUMN: pd.date_range(
            "2017-02-01",
            periods=567,
            freq="D"
        ),
        TARGET_COLUMN: np.arange(
            1, 568
        )
    })


def test_perfect_forecast():

    metrics = calculate_metrics(
        [100, 200, 300],
        [100, 200, 300]
    )

    assert metrics["mae"] == 0

    assert metrics["rmse"] == 0

    assert metrics["wape"] == 0


def test_metric_calculation():

    metrics = calculate_metrics(
        [100, 200],
        [110, 180]
    )

    assert np.isclose(
        metrics["mae"], 15
    )

    assert np.isclose(
        metrics["wape"], 10
    )

    assert np.isclose(
        metrics["bias"], -5
    )


def test_zero_actuals():

    metrics = calculate_metrics(
        [0, 0],
        [10, 20]
    )

    assert metrics["mape"] is None

    assert metrics["wape"] is None

    assert metrics["mae"] == 15


def test_naive_forecast(history):

    forecast = forecast_baseline(
        history,
        "naive",
        horizon=30
    )

    assert len(forecast) == 30

    assert (
        forecast["predicted_orders"] == 567
    ).all()


def test_seasonal_naive(history):

    forecast = forecast_baseline(
        history,
        "seasonal_naive",
        horizon=14
    )

    expected = list(
        range(561, 568)
    ) * 2

    assert (
        forecast["predicted_orders"].tolist()
        == expected
    )


def test_validation_folds(history):

    folds = list(
        create_validation_folds(history)
    )

    assert len(folds) == 3

    assert [
        len(train)
        for _, train, _ in folds
    ] == [447, 477, 507]

    for _, train, validation in folds:

        assert len(validation) == 30

        assert (
            train[DATE_COLUMN].max()
            < validation[DATE_COLUMN].min()
        )

    final_test = history.tail(TEST_DAYS)

    assert (
        folds[-1][2][DATE_COLUMN].max()
        < final_test[DATE_COLUMN].min()
    )


def test_recursive_prediction(history):

    class LagModel:

        def predict(self, X):

            return (
                X["lag_1"].to_numpy() + 1
            )

    model = LagModel()

    forecast = recursive_forecast(
        model,
        history,
        horizon=3
    )

    assert forecast[
        "predicted_orders"
    ].tolist() == [
        568, 569, 570
    ]

    assert len(history) == 567

    assert forecast[
        DATE_COLUMN
    ].iloc[0] == (
        history[DATE_COLUMN].iloc[-1]
        + pd.Timedelta(days=1)
    )


def test_negative_prediction(history):

    class NegativeModel:

        def predict(self, X):

            return np.array([-10.0])

    forecast = recursive_forecast(
        NegativeModel(),
        history,
        horizon=3
    )

    assert (
        forecast["predicted_orders"] == 0
    ).all()
