
import json

import pandas as pd

from ml.dataset import (
    load_demand_data,
    validate_demand_data,
    ML_REPORTS_DIR,
)

from ml.backtesting import (
    create_validation_folds
)

from ml.baselines import BASELINE_MODELS

from ml.models import ML_MODELS

from ml.forecast_engine import generate_forecast

from ml.ensemble import combine_forecasts

from ml.evaluate import calculate_metrics

from config.model_search import (
    SEASONAL_WINDOWS,
    ENSEMBLE_WEIGHTS,
)

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
)


def load_best_parameters():

    path = (
        ML_REPORTS_DIR
        / "best_model_parameters.json"
    )

    with open(path, "r") as file:

        return json.load(file)


def evaluate_predictions(
    validation,
    forecast
):

    """Align actual and predicted values by date."""

    actual = validation[
        [DATE_COLUMN, TARGET_COLUMN]
    ].copy()

    actual[DATE_COLUMN] = pd.to_datetime(
        actual[DATE_COLUMN]
    )

    forecast = forecast.copy()

    forecast[DATE_COLUMN] = pd.to_datetime(
        forecast[DATE_COLUMN]
    )

    comparison = actual.merge(
        forecast,
        on=DATE_COLUMN,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if (
        len(comparison) != len(validation)
        or not comparison["_merge"].eq("both").all()
    ):

        raise ValueError(
            "Forecast dates do not match actual dates."
        )

    comparison = comparison.drop(
        columns="_merge"
    ).sort_values(DATE_COLUMN)

    metrics = calculate_metrics(
        comparison[TARGET_COLUMN],
        comparison["predicted_orders"]
    )

    return metrics, comparison

def create_candidates(best_parameters):

    """Define all individual forecasting candidates."""

    candidates = {}

    for model_name in BASELINE_MODELS:

        candidates[model_name] = {
            "type": "baseline",
            "model": model_name
        }

    for model_name in ML_MODELS:

        candidates[f"{model_name}_default"] = {
            "type": "ml",
            "model": model_name,
            "params": {}
        }

        candidates[f"{model_name}_tuned"] = {
            "type": "ml",
            "model": model_name,
            "params": best_parameters[
                model_name
            ]["params"]
        }

    for weeks in SEASONAL_WINDOWS:

        candidates[f"seasonal_average_{weeks}w"] = {
            "type": "seasonal_average",
            "weeks": weeks
        }

    return candidates

def create_leaderboard(results):

    results_df = pd.DataFrame(results)

    leaderboard = (
        results_df.groupby("model")
        .agg(
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            mean_rmse=("rmse", "mean"),
            mean_mape=("mape", "mean"),
            mean_wape=("wape", "mean"),
            mean_bias=("bias", "mean")
        )
        .reset_index()
        .sort_values(
            ["mean_mae", "model"]
        )
        .reset_index(drop=True)
    )

    leaderboard.insert(
        0,
        "rank",
        range(1, len(leaderboard) + 1)
    )

    return leaderboard

def run_model_selection():

    history = load_demand_data()

    validate_demand_data(history)

    best_parameters = load_best_parameters()

    candidates = create_candidates(
        best_parameters
    )

    folds = list(
        create_validation_folds(history)
    )

    results = []

    all_predictions = []

    forecast_cache = {}

    def record_result(
        name,
        fold,
        validation,
        forecast
    ):

        metrics, comparison = (
            evaluate_predictions(
                validation,
                forecast
            )
        )

        results.append({
            "model": name,
            "fold": fold,
            **metrics
        })

        comparison["model"] = name

        comparison["fold"] = fold

        all_predictions.append(comparison)

    print("\nEVALUATING INDIVIDUAL MODELS\n")

    for name, specification in candidates.items():

        for fold, train, validation in folds:

            forecast = generate_forecast(
                train,
                specification,
                horizon=len(validation)
            )

            forecast_cache[(name, fold)] = (
                forecast.copy()
            )

            record_result(
                name,
                fold,
                validation,
                forecast
            )

        model_results = [
            row["mae"]
            for row in results
            if row["model"] == name
        ]

        mean_mae = (
            sum(model_results)
            / len(model_results)
        )

        print(
            f"{name:30s} | "
            f"MAE: {mean_mae:.2f}"
        )

    individual_leaderboard = (
        create_leaderboard(results)
    )

    seasonal_results = individual_leaderboard[
        individual_leaderboard["model"]
        .str.startswith("seasonal_average_")
    ]

    best_seasonal_name = (
        seasonal_results.iloc[0]["model"]
    )

    print(
        f"\nBest seasonal average: "
        f"{best_seasonal_name}"
    )

    print("\nEVALUATING HYBRID ENSEMBLES\n")

    for model_name in ML_MODELS:

        tuned_name = f"{model_name}_tuned"

        for weight in ENSEMBLE_WEIGHTS:

            name = (
                f"ensemble_{model_name}"
                f"_s{int(weight * 100)}"
            )

            candidates[name] = {
                "type": "ensemble",

                "seasonal": candidates[
                    best_seasonal_name
                ],

                "ml": candidates[
                    tuned_name
                ],

                "weight": weight
            }

            for fold, _, validation in folds:

                seasonal_forecast = (
                    forecast_cache[
                        (best_seasonal_name, fold)
                    ]
                )

                ml_forecast = forecast_cache[
                    (tuned_name, fold)
                ]

                forecast = combine_forecasts(
                    seasonal_forecast,
                    ml_forecast,
                    seasonal_weight=weight
                )

                record_result(
                    name,
                    fold,
                    validation,
                    forecast
                )

            model_results = [
                row["mae"]
                for row in results
                if row["model"] == name
            ]

            mean_mae = (
                sum(model_results)
                / len(model_results)
            )

            print(
                f"{name:30s} | "
                f"MAE: {mean_mae:.2f}"
            )

    leaderboard = create_leaderboard(results)

    results_df = pd.DataFrame(results)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    leaderboard.to_csv(
        ML_REPORTS_DIR
        / "final_model_leaderboard.csv",
        index=False
    )

    results_df.to_csv(
        ML_REPORTS_DIR
        / "final_validation_metrics.csv",
        index=False
    )

    predictions_df.to_csv(
        ML_REPORTS_DIR
        / "final_validation_predictions.csv",
        index=False
    )

    winner = leaderboard.iloc[0]

    winner_name = winner["model"]

    selection = {
        "model_name": winner_name,

        "specification": candidates[
            winner_name
        ],

        "selection_metric": "mean_validation_mae",

        "validation_metrics": {
            "mae": float(winner["mean_mae"]),
            "rmse": float(winner["mean_rmse"]),
            "mape": float(winner["mean_mape"]),
            "wape": float(winner["mean_wape"]),
            "bias": float(winner["mean_bias"]),
            "std_mae": float(winner["std_mae"])
        },

        "candidate_count": len(candidates),

        "validation_folds": len(folds),

        "final_test_evaluated": False
    }

    output_path = (
        ML_REPORTS_DIR
        / "selected_model.json"
    )

    with open(output_path, "w") as file:

        json.dump(
            selection,
            file,
            indent=4
        )

    print("\nFINAL MODEL LEADERBOARD\n")

    print(
        leaderboard.round(2)
        .to_string(index=False)
    )

    print("\nSELECTED MODEL\n")

    print(
        json.dumps(selection, indent=4)
    )

    print(
        f"\nSelection saved to: {output_path}"
    )

    return selection
if __name__ == "__main__":

    run_model_selection()
