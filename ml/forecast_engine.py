
import pandas as pd

from ml.baselines import (
    BASELINE_MODELS,
    forecast_baseline,
    forecast_seasonal_average,
)

from ml.models import (
    ML_MODELS,
    create_model,
)

from ml.features import (
    build_features,
    get_feature_target,
)

from ml.predict import recursive_forecast

from ml.ensemble import combine_forecasts

from config.ml_config import FORECAST_HORIZON


def fit_ml_model(
    history: pd.DataFrame,
    model_name: str,
    params: dict | None = None
):
    """Train an ML forecasting model."""

    features = build_features(history)

    X_train, y_train = get_feature_target(
        features
    )

    model = create_model(
        model_name,
        params
    )

    model.fit(X_train, y_train)

    return model


def generate_forecast(
    history: pd.DataFrame,
    specification: dict,
    horizon: int = FORECAST_HORIZON
) -> pd.DataFrame:
    """Generate forecasts using a model specification."""

    model_type = specification["type"]

    if model_type == "baseline":

        return forecast_baseline(
            history=history,
            model_name=specification["model"],
            horizon=horizon
        )

    elif model_type == "seasonal_average":

        return forecast_seasonal_average(
            history=history,
            horizon=horizon,
            weeks=specification["weeks"]
        )

    elif model_type == "ml":

        model = fit_ml_model(
            history,
            specification["model"],
            specification.get("params", {})
        )

        return recursive_forecast(
            model,
            history,
            horizon=horizon
        )

    elif model_type == "ensemble":

        seasonal_forecast = generate_forecast(
            history,
            specification["seasonal"],
            horizon
        )

        ml_forecast = generate_forecast(
            history,
            specification["ml"],
            horizon
        )

        return combine_forecasts(
            seasonal_forecast,
            ml_forecast,
            seasonal_weight=specification["weight"]
        )

    raise ValueError(
        f"Unknown model type: {model_type}"
    )
