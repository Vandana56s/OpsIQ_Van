
import json
import platform

from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn
import xgboost

from ml.dataset import (
    load_demand_data,
    validate_demand_data,
    ML_REPORTS_DIR,
)

from ml.features import (
    FEATURE_COLUMNS,
    build_features,
    get_feature_target,
)

from ml.forecast_engine import fit_ml_model

from ml.explainability import generate_feature_importance

from config.settings import BASE_DIR

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    FORECAST_HORIZON,
)


MODEL_DIR = BASE_DIR / "artifacts" / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = MODEL_DIR / "forecast_model.joblib"

METADATA_PATH = MODEL_DIR / "forecast_metadata.json"


def train_deployment_model():

    history = load_demand_data()

    validate_demand_data(history)

    with open(
        ML_REPORTS_DIR / "selected_model.json"
    ) as file:

        selection = json.load(file)

    with open(
        ML_REPORTS_DIR / "final_evaluation.json"
    ) as file:

        evaluation = json.load(file)

    specification = selection["specification"]

    if specification != evaluation["specification"]:

        raise ValueError(
            "Selected and evaluated specifications differ."
        )

    if not evaluation["final_test_evaluated"]:

        raise ValueError(
            "Final evaluation has not been completed."
        )

    if specification["type"] != "ensemble":

        raise ValueError(
            "Expected the selected ensemble model."
        )

    ml_specification = specification["ml"]

    model = fit_ml_model(
        history,
        ml_specification["model"],
        ml_specification["params"]
    )

    features = build_features(history)

    X_train, y_train = get_feature_target(features)

    print("\nDEPLOYMENT MODEL TRAINING\n")

    print(f"Historical rows: {len(history)}")

    print(f"Training samples: {len(X_train)}")

    print(f"Features: {len(FEATURE_COLUMNS)}")

    generate_feature_importance(model)

    artifact = {

        "model": model,

        "specification": specification,

        "feature_columns": FEATURE_COLUMNS.copy(),

        "history": history[
            [DATE_COLUMN, TARGET_COLUMN]
        ].copy()
    }

    joblib.dump(
        artifact,
        MODEL_PATH,
        compress=3
    )

    metadata = {

        "model_name": selection["model_name"],

        "model_version": "1.0.0",

        "trained_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "data_source": "Olist historical dataset",

        "historical_demo": True,

        "specification": specification,

        "training_start": str(
            history[DATE_COLUMN].min().date()
        ),

        "training_end": str(
            history[DATE_COLUMN].max().date()
        ),

        "historical_rows": len(history),

        "training_samples": len(X_train),

        "feature_count": len(FEATURE_COLUMNS),

        "feature_columns": FEATURE_COLUMNS,

        "forecast_horizon": FORECAST_HORIZON,

        "validation_metrics": evaluation[
            "validation_metrics"
        ],

        "historical_holdout_metrics": evaluation[
            "test_metrics"
        ],

        "prediction_interval": evaluation[
            "prediction_interval"
        ],

        "reliability_status": "caution",

        "limitations": [

            "Historical holdout showed systematic underforecasting.",

            "Seasonal Naive outperformed the ensemble on the holdout.",

            "Prediction interval coverage was below its nominal target.",

            "Deployment model was refitted on all selected historical data.",

            "No independent evaluation of the refitted model is available."
        ],

        "library_versions": {

            "python": platform.python_version(),

            "pandas": pd.__version__,

            "scikit_learn": sklearn.__version__,

            "xgboost": xgboost.__version__,

            "joblib": joblib.__version__
        }
    }

    with open(METADATA_PATH, "w") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print(f"\nModel saved to: {MODEL_PATH}")

    print(f"Metadata saved to: {METADATA_PATH}")

    return metadata


if __name__ == "__main__":

    train_deployment_model()
