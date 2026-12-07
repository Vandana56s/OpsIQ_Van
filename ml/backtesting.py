
import pandas as pd

from ml.dataset import (
    load_demand_data,
    validate_demand_data,
    ML_REPORTS_DIR,
)

from ml.features import (
    build_features,
    get_feature_target,
)

from ml.baselines import (
    BASELINE_MODELS,
    forecast_baseline,
)

from ml.models import (
    ML_MODELS,
    create_model,
)

from ml.predict import recursive_forecast

from ml.evaluate import calculate_metrics

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    FORECAST_HORIZON,
    VALIDATION_FOLDS,
    TEST_DAYS,
    MAX_LOOKBACK,
)


ALL_MODELS = (
    BASELINE_MODELS + ML_MODELS
)


def create_validation_folds(
    history: pd.DataFrame
):

    """Create expanding-window validation folds."""

    history = history.sort_values(
        DATE_COLUMN
    ).reset_index(drop=True)

    validation_start = (
        len(history)
        - TEST_DAYS
        - VALIDATION_FOLDS * FORECAST_HORIZON
    )

    if validation_start <= MAX_LOOKBACK:
        raise ValueError(
            "Insufficient training history."
        )

    for fold in range(VALIDATION_FOLDS):

        train_end = (
            validation_start
            + fold * FORECAST_HORIZON
        )

        validation_end = (
            train_end + FORECAST_HORIZON
        )

        train = history.iloc[
            :train_end
        ].copy()

        validation = history.iloc[
            train_end:validation_end
        ].copy()

        yield fold + 1, train, validation


def evaluate_model(
    model_name,
    train,
    validation
):

    """Fit and evaluate a model on one fold."""

    if model_name in BASELINE_MODELS:

        forecast = forecast_baseline(
            history=train,
            model_name=model_name,
            horizon=len(validation)
        )

    else:

        train_features = build_features(
            train
        )

        X_train, y_train = (
            get_feature_target(train_features)
        )

        model = create_model(
            model_name
        )

        model.fit(
            X_train,
            y_train
        )

        forecast = recursive_forecast(
            model=model,
            history=train,
            horizon=len(validation)
        )

    actual = validation[
        [DATE_COLUMN, TARGET_COLUMN]
    ].copy()

    actual[DATE_COLUMN] = pd.to_datetime(
        actual[DATE_COLUMN]
    )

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
            "Forecast and actual dates do not match."
        )

    comparison = comparison.drop(
        columns="_merge"
    )

    metrics = calculate_metrics(
        comparison[TARGET_COLUMN],
        comparison["predicted_orders"]
    )

    return metrics, comparison

def run_backtesting():

    history = load_demand_data()

    validate_demand_data(history)

    results = []

    all_predictions = []

    for fold, train, validation in (
        create_validation_folds(history)
    ):

        print("\n" + "=" * 60)

        print(f"VALIDATION FOLD {fold}")

        print("=" * 60)

        print(
            f"Training rows: {len(train)}"
        )

        print(
            f"Training cutoff: "
            f"{train[DATE_COLUMN].max().date()}"
        )

        print(
            f"Validation start: "
            f"{validation[DATE_COLUMN].min().date()}"
        )

        print(
            f"Validation end: "
            f"{validation[DATE_COLUMN].max().date()}"
        )

        for model_name in ALL_MODELS:

            metrics, predictions = (
                evaluate_model(
                    model_name,
                    train,
                    validation
                )
            )

            results.append({
                "model": model_name,
                "fold": fold,
                **metrics
            })

            predictions["model"] = model_name

            predictions["fold"] = fold

            all_predictions.append(
                predictions
            )

            print(
                f"{model_name:18s} | "
                f"MAE: {metrics['mae']:.2f} | "
                f"RMSE: {metrics['rmse']:.2f} | "
                f"WAPE: {metrics['wape']:.2f}%"
            )

    results_df = pd.DataFrame(results)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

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
        .sort_values("mean_mae")
        .reset_index(drop=True)
    )

    leaderboard.insert(
        0,
        "rank",
        range(1, len(leaderboard) + 1)
    )

    results_df.to_csv(
        ML_REPORTS_DIR
        / "backtest_fold_metrics.csv",
        index=False
    )

    predictions_df.to_csv(
        ML_REPORTS_DIR
        / "backtest_predictions.csv",
        index=False
    )

    leaderboard.to_csv(
        ML_REPORTS_DIR
        / "model_leaderboard.csv",
        index=False
    )

    print("\n" + "=" * 60)

    print("MODEL LEADERBOARD")

    print("=" * 60)

    print(
        leaderboard.round(2)
        .to_string(index=False)
    )

    best_model = leaderboard.iloc[0]["model"]

    print(f"\nBest validation model: {best_model}")

    print(
        f"\nReports saved to: {ML_REPORTS_DIR}"
    )

    return leaderboard


if __name__ == "__main__":

    run_backtesting()
