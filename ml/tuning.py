
import json

import pandas as pd

from sklearn.model_selection import ParameterGrid

from ml.dataset import (
    load_demand_data,
    validate_demand_data,
    ML_REPORTS_DIR,
)

from ml.features import (
    build_features,
    get_feature_target,
)

from ml.backtesting import (
    create_validation_folds
)

from ml.models import create_model

from ml.predict import recursive_forecast

from ml.evaluate import calculate_metrics

from config.model_search import (
    MODEL_SEARCH_SPACE
)

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
)


def prepare_folds(history):

    """Prepare reusable training data for each fold."""

    prepared = []

    for fold, train, validation in (
        create_validation_folds(history)
    ):

        features = build_features(train)

        X_train, y_train = get_feature_target(
            features
        )

        prepared.append({
            "fold": fold,
            "history": train,
            "validation": validation,
            "X_train": X_train,
            "y_train": y_train
        })

    return prepared


def evaluate_configuration(
    model_name,
    params,
    folds
):

    """Evaluate one parameter configuration."""

    results = []

    for fold_data in folds:

        model = create_model(
            model_name,
            params
        )

        model.fit(
            fold_data["X_train"],
            fold_data["y_train"]
        )

        validation = fold_data["validation"]

        forecast = recursive_forecast(
            model,
            fold_data["history"],
            horizon=len(validation)
        )

        comparison = validation.merge(
            forecast,
            on=DATE_COLUMN,
            how="outer",
            validate="one_to_one",
            indicator=True
        )

        if (
            len(comparison) != len(validation)
            or not comparison["_merge"].eq(
                "both"
            ).all()
        ):
            raise ValueError(
                "Forecast dates do not match."
            )

        metrics = calculate_metrics(
            comparison[TARGET_COLUMN],
            comparison["predicted_orders"]
        )

        results.append({
            "model": model_name,
            "params": json.dumps(
                params,
                sort_keys=True
            ),
            "fold": fold_data["fold"],
            **metrics
        })

    return results


def run_tuning():

    history = load_demand_data()

    validate_demand_data(history)

    folds = prepare_folds(history)

    all_results = []

    for model_name, search_space in (
        MODEL_SEARCH_SPACE.items()
    ):

        configurations = list(
            ParameterGrid(search_space)
        )

        print("\n" + "=" * 60)

        print(f"TUNING: {model_name}")

        print(
            f"Configurations: "
            f"{len(configurations)}"
        )

        print("=" * 60)

        for index, params in enumerate(
            configurations,
            start=1
        ):

            results = evaluate_configuration(
                model_name,
                params,
                folds
            )

            all_results.extend(results)

            mean_mae = (
                pd.DataFrame(results)["mae"]
                .mean()
            )

            print(
                f"[{index}/{len(configurations)}] "
                f"MAE: {mean_mae:.2f} | "
                f"{params}"
            )

    results_df = pd.DataFrame(
        all_results
    )

    summary = (
        results_df
        .groupby(
            ["model", "params"],
            as_index=False
        )
        .agg(
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            mean_rmse=("rmse", "mean"),
            mean_wape=("wape", "mean"),
            mean_mape=("mape", "mean"),
            mean_bias=("bias", "mean")
        )
        .sort_values("mean_mae")
        .reset_index(drop=True)
    )

    best_per_model = (
        summary
        .drop_duplicates(
            subset="model",
            keep="first"
        )
        .reset_index(drop=True)
    )

    results_df.to_csv(
        ML_REPORTS_DIR
        / "tuning_fold_metrics.csv",
        index=False
    )

    summary.to_csv(
        ML_REPORTS_DIR
        / "tuning_results.csv",
        index=False
    )

    best_per_model.to_csv(
        ML_REPORTS_DIR
        / "tuned_model_leaderboard.csv",
        index=False
    )

    best_parameters = {}

    for _, row in best_per_model.iterrows():

        best_parameters[row["model"]] = {
            "params": json.loads(row["params"]),
            "validation_mae": float(
                row["mean_mae"]
            ),
            "validation_wape": float(
                row["mean_wape"]
            )
        }

    output_path = (
        ML_REPORTS_DIR
        / "best_model_parameters.json"
    )

    with open(output_path, "w") as file:

        json.dump(
            best_parameters,
            file,
            indent=4
        )

    print("\nBEST TUNED MODELS\n")

    print(
        best_per_model.round(2)
        .to_string(index=False)
    )

    print("\nBEST PARAMETERS\n")

    print(
        json.dumps(
            best_parameters,
            indent=4
        )
    )

    print(
        f"\nReports saved to: "
        f"{ML_REPORTS_DIR}"
    )

    return best_per_model


if __name__ == "__main__":

    run_tuning()
