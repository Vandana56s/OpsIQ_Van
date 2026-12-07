
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBRegressor

from config.ml_config import RANDOM_STATE


ML_MODELS = (
    "ridge",
    "random_forest",
    "xgboost"
)


def create_model(
    model_name: str,
    params: dict | None = None
):

    """Create a model with optional custom parameters."""

    params = params or {}

    if model_name == "ridge":

        defaults = {
            "alpha": 10.0
        }

        defaults.update(params)

        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(**defaults))
        ])

    elif model_name == "random_forest":

        defaults = {
            "n_estimators": 200,
            "max_depth": 6,
            "min_samples_leaf": 5,
            "max_features": 0.8,
            "random_state": RANDOM_STATE,
            "n_jobs": 2
        }

        defaults.update(params)

        return RandomForestRegressor(
            **defaults
        )

    elif model_name == "xgboost":

        defaults = {
            "objective": "reg:squarederror",
            "n_estimators": 200,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 5.0,
            "tree_method": "hist",
            "random_state": RANDOM_STATE,
            "n_jobs": 2,
            "verbosity": 0
        }

        defaults.update(params)

        return XGBRegressor(
            **defaults
        )

    raise ValueError(
        f"Unknown model: {model_name}"
    )
