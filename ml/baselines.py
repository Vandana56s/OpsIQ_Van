
import numpy as np
import pandas as pd

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    FORECAST_HORIZON,
)


BASELINE_MODELS = (
    "naive",
    "seasonal_naive",
    "moving_average"
)


def forecast_baseline(
    history: pd.DataFrame,
    model_name: str,
    horizon: int = FORECAST_HORIZON,
    window: int = 7
) -> pd.DataFrame:

    """Generate a multi-day baseline forecast."""

    if model_name not in BASELINE_MODELS:
        raise ValueError(
            f"Unknown baseline: {model_name}"
        )

    if horizon <= 0 or window <= 0:
        raise ValueError(
            "Horizon and window must be positive."
        )

    history = history.sort_values(
        DATE_COLUMN
    ).copy()

    values = history[
        TARGET_COLUMN
    ].astype(float).tolist()

    required_history = (
        7 if model_name == "seasonal_naive"
        else window if model_name == "moving_average"
        else 1
    )

    if len(values) < required_history:
        raise ValueError(
            "Insufficient historical data."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Invalid historical demand."
        )

    if np.any(np.asarray(values) < 0):
        raise ValueError(
            "Negative historical demand."
        )

    last_date = pd.Timestamp(
        history[DATE_COLUMN].iloc[-1]
    )

    predictions = []

    for step in range(1, horizon + 1):

        if model_name == "naive":

            prediction = values[-1]

        elif model_name == "seasonal_naive":

            prediction = values[-7]

        else:

            prediction = np.mean(
                values[-window:]
            )

        prediction = float(
            max(0, prediction)
        )

        predictions.append({
            DATE_COLUMN: (
                last_date
                + pd.Timedelta(days=step)
            ),
            "predicted_orders": prediction
        })

        values.append(prediction)

    return pd.DataFrame(predictions)

def forecast_seasonal_average(
    history: pd.DataFrame,
    horizon: int = FORECAST_HORIZON,
    weeks: int = 4
) -> pd.DataFrame:

    """Forecast using historical weekday averages."""

    if horizon <= 0 or weeks <= 0:
        raise ValueError(
            "Horizon and weeks must be positive."
        )

    history = history.sort_values(
        DATE_COLUMN
    ).copy()

    history[DATE_COLUMN] = pd.to_datetime(
        history[DATE_COLUMN]
    )

    if not history[DATE_COLUMN].diff().dropna().eq(
        pd.Timedelta(days=1)
    ).all():
        raise ValueError(
            "History must contain continuous dates."
        )

    values = history[
        TARGET_COLUMN
    ].astype(float).to_numpy()

    required_days = weeks * 7

    if len(values) < required_days:
        raise ValueError(
            "Insufficient historical data."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Invalid historical demand."
        )

    if (values < 0).any():
        raise ValueError(
            "Negative historical demand."
        )

    recent_values = values[-required_days:]

    weekly_matrix = recent_values.reshape(
        weeks, 7
    )

    weekday_profile = weekly_matrix.mean(
        axis=0
    )

    last_date = history[
        DATE_COLUMN
    ].iloc[-1]

    predictions = []

    for step in range(1, horizon + 1):

        position = (step - 1) % 7

        prediction = weekday_profile[position]

        predictions.append({
            DATE_COLUMN: (
                last_date
                + pd.Timedelta(days=step)
            ),
            "predicted_orders": float(prediction)
        })

    return pd.DataFrame(predictions)
