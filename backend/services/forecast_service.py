
import json

from functools import lru_cache

import joblib
import pandas as pd

from ml.train_forecast import (
    MODEL_PATH,
    METADATA_PATH,
)

from ml.features import FEATURE_COLUMNS

from ml.predict import recursive_forecast

from ml.baselines import (
    forecast_baseline,
    forecast_seasonal_average,
)

from ml.ensemble import combine_forecasts

from config.ml_config import (
    DATE_COLUMN,
    FORECAST_HORIZON,
)


@lru_cache(maxsize=1)
def load_forecast_artifacts():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Forecast model not found. "
            "Run python -m ml.train_forecast"
        )

    artifact = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:

        metadata = json.load(file)

    if artifact["feature_columns"] != FEATURE_COLUMNS:

        raise ValueError(
            "Saved model feature schema does not match."
        )

    if artifact["specification"] != metadata["specification"]:

        raise ValueError(
            "Model specification mismatch."
        )

    return artifact, metadata


def validate_horizon(horizon):

    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or not 1 <= horizon <= FORECAST_HORIZON
    ):

        raise ValueError(
            f"Horizon must be an integer "
            f"between 1 and {FORECAST_HORIZON}."
        )


def forecast_demand(
    horizon: int = FORECAST_HORIZON,
    method: str = "hybrid"
):

    validate_horizon(horizon)

    if method not in (
        "hybrid",
        "seasonal_naive"
    ):

        raise ValueError(
            f"Unsupported forecasting method: {method}"
        )

    artifact, metadata = load_forecast_artifacts()

    history = artifact["history"].copy()

    specification = artifact["specification"]

    if method == "hybrid":

        seasonal = forecast_seasonal_average(
            history,
            horizon=horizon,
            weeks=specification["seasonal"]["weeks"]
        )

        ml_forecast = recursive_forecast(
            artifact["model"],
            history,
            horizon=horizon
        )

        forecast = combine_forecasts(
            seasonal,
            ml_forecast,
            seasonal_weight=specification["weight"]
        )

        interval = metadata["prediction_interval"]

        forecast["lower_bound"] = (

            forecast["predicted_orders"]

            + interval["lower_residual_quantile"]

        ).clip(lower=0)

        forecast["upper_bound"] = (

            forecast["predicted_orders"]

            + interval["upper_residual_quantile"]

        ).clip(lower=0)

    else:

        forecast = forecast_baseline(
            history,
            model_name="seasonal_naive",
            horizon=horizon
        )

    return forecast, metadata


def get_forecast_summary(
    horizon: int = FORECAST_HORIZON,
    method: str = "hybrid"
):

    forecast, metadata = forecast_demand(
        horizon,
        method
    )

    peak_index = forecast[
        "predicted_orders"
    ].idxmax()

    minimum_index = forecast[
        "predicted_orders"
    ].idxmin()

    peak = forecast.loc[peak_index]

    minimum = forecast.loc[minimum_index]

    records = forecast.copy()

    records[DATE_COLUMN] = pd.to_datetime(
        records[DATE_COLUMN]
    ).dt.strftime("%Y-%m-%d")

    numeric_columns = records.select_dtypes(
        include="number"
    ).columns

    records[numeric_columns] = (
        records[numeric_columns].round(2)
    )

    result = {

        "status": "success",

        "method": method,

        "historical_demo": True,

        "data_cutoff": metadata["training_end"],

        "forecast_start": str(
            forecast[DATE_COLUMN].min().date()
        ),

        "forecast_end": str(
            forecast[DATE_COLUMN].max().date()
        ),

        "horizon_days": horizon,

        "total_predicted_orders": round(
            float(forecast["predicted_orders"].sum()),
            2
        ),

        "average_daily_orders": round(
            float(forecast["predicted_orders"].mean()),
            2
        ),

        "peak_demand": {

            "date": str(
                peak[DATE_COLUMN].date()
            ),

            "predicted_orders": round(
                float(peak["predicted_orders"]),
                2
            )
        },

        "minimum_demand": {

            "date": str(
                minimum[DATE_COLUMN].date()
            ),

            "predicted_orders": round(
                float(minimum["predicted_orders"]),
                2
            )
        },

        "daily_forecast": records.to_dict(
            orient="records"
        ),

        "warning": (
            "This is a historical demonstration, "
            "not a current business forecast."
        )
    }

    if method == "hybrid":

        result["model_name"] = metadata["model_name"]

        result["historical_holdout_metrics"] = (
            metadata["historical_holdout_metrics"]
        )

        result["prediction_interval"] = (
            metadata["prediction_interval"]
        )

        result["reliability_status"] = (
            metadata["reliability_status"]
        )

        result["limitations"] = metadata["limitations"]

    else:

        result["model_name"] = "seasonal_naive"

        result["limitations"] = [

            "Repeats the most recent weekly demand pattern.",

            "Prediction intervals are not calibrated for this method."
        ]

    return result


if __name__ == "__main__":

    summary = get_forecast_summary(
        horizon=30
    )

    print(
        json.dumps(
            summary,
            indent=4
        )
    )
