
import numpy as np
import pandas as pd

from ml.features import (
    build_next_day_features
)

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    FORECAST_HORIZON,
)


def recursive_forecast(
    model,
    history: pd.DataFrame,
    horizon: int = FORECAST_HORIZON
) -> pd.DataFrame:

    """Forecast future demand recursively."""

    if horizon <= 0:
        raise ValueError(
            "Forecast horizon must be positive."
        )

    history = history[
        [DATE_COLUMN, TARGET_COLUMN]
    ].copy()

    history[DATE_COLUMN] = pd.to_datetime(
        history[DATE_COLUMN]
    )

    history = history.sort_values(
        DATE_COLUMN
    ).reset_index(drop=True)

    history[TARGET_COLUMN] = (
        history[TARGET_COLUMN].astype(float)
    )

    predictions = []

    for step in range(1, horizon + 1):

        X_next = build_next_day_features(
            history
        )

        prediction = float(
            model.predict(X_next)[0]
        )

        if not np.isfinite(prediction):
            raise ValueError(
                "Model returned invalid prediction."
            )

        prediction = max(
            0.0,
            prediction
        )

        next_date = (
            history[DATE_COLUMN].iloc[-1]
            + pd.Timedelta(days=1)
        )

        predictions.append({
            DATE_COLUMN: next_date,
            "predicted_orders": prediction
        })

        next_row = pd.DataFrame({
            DATE_COLUMN: [next_date],
            TARGET_COLUMN: [prediction]
        })

        history = pd.concat(
            [history, next_row],
            ignore_index=True
        )

    return pd.DataFrame(predictions)
