
import numpy as np
import pandas as pd

from config.ml_config import DATE_COLUMN


def combine_forecasts(
    seasonal_forecast: pd.DataFrame,
    ml_forecast: pd.DataFrame,
    seasonal_weight: float = 0.5
) -> pd.DataFrame:

    """Combine two date-aligned forecasts."""

    if not 0 <= seasonal_weight <= 1:

        raise ValueError(
            "Weight must be between 0 and 1."
        )

    seasonal = seasonal_forecast[
        [DATE_COLUMN, "predicted_orders"]
    ].copy()

    ml = ml_forecast[
        [DATE_COLUMN, "predicted_orders"]
    ].copy()

    seasonal[DATE_COLUMN] = pd.to_datetime(
        seasonal[DATE_COLUMN]
    )

    ml[DATE_COLUMN] = pd.to_datetime(
        ml[DATE_COLUMN]
    )

    combined = seasonal.merge(
        ml,
        on=DATE_COLUMN,
        how="outer",
        suffixes=("_seasonal", "_ml"),
        validate="one_to_one",
        indicator=True
    )

    if (
        combined.empty
        or not combined["_merge"].eq("both").all()
    ):

        raise ValueError(
            "Forecast dates do not match."
        )

    ml_weight = 1 - seasonal_weight

    combined["predicted_orders"] = (

        seasonal_weight
        * combined["predicted_orders_seasonal"]

        + ml_weight
        * combined["predicted_orders_ml"]
    )

    if not np.isfinite(
        combined["predicted_orders"]
    ).all():

        raise ValueError(
            "Invalid ensemble predictions."
        )

    return combined[
        [DATE_COLUMN, "predicted_orders"]
    ].sort_values(
        DATE_COLUMN
    ).reset_index(drop=True)
