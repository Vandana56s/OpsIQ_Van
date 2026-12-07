
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ml.dataset import (
    load_demand_data,
    validate_demand_data,
    ML_REPORTS_DIR,
)

from ml.forecast_engine import generate_forecast

from ml.model_selection import evaluate_predictions

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    FORECAST_HORIZON,
)

from config.settings import PLOTS_DIR


ML_PLOTS_DIR = PLOTS_DIR / "ml"

ML_PLOTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def split_final_holdout(
    history,
    horizon=FORECAST_HORIZON
):
    """Reserve the last horizon days for testing."""

    if horizon <= 0 or len(history) <= horizon:

        raise ValueError(
            "Invalid holdout horizon."
        )

    history = history.sort_values(
        DATE_COLUMN
    ).reset_index(drop=True)

    train = history.iloc[:-horizon].copy()

    test = history.iloc[-horizon:].copy()

    train_end = pd.Timestamp(
        train[DATE_COLUMN].max()
    )

    test_start = pd.Timestamp(
        test[DATE_COLUMN].min()
    )

    if test_start - train_end != pd.Timedelta(days=1):

        raise ValueError(
            "Training and test dates are not continuous."
        )

    return train, test


def load_selected_model():

    path = (
        ML_REPORTS_DIR
        / "selected_model.json"
    )

    with open(path, "r") as file:

        return json.load(file)

def analyze_residuals(comparison):

    """Analyze actual minus predicted demand."""

    residuals = comparison.copy()

    residuals["residual"] = (
        residuals[TARGET_COLUMN]
        - residuals["predicted_orders"]
    )

    residuals["absolute_error"] = (
        residuals["residual"].abs()
    )

    residuals["squared_error"] = (
        residuals["residual"] ** 2
    )

    residuals["forecast_day"] = np.arange(
        1, len(residuals) + 1
    )

    residuals["day_of_week"] = pd.to_datetime(
        residuals[DATE_COLUMN]
    ).dt.day_name()

    summary = {

        "mean_residual": float(
            residuals["residual"].mean()
        ),

        "residual_std": float(
            residuals["residual"].std()
        ),

        "median_absolute_error": float(
            residuals["absolute_error"].median()
        ),

        "maximum_absolute_error": float(
            residuals["absolute_error"].max()
        ),

        "underforecast_days": int(
            (residuals["residual"] > 0).sum()
        ),

        "overforecast_days": int(
            (residuals["residual"] < 0).sum()
        ),

        "exact_forecast_days": int(
            (residuals["residual"] == 0).sum()
        )
    }

    return residuals, summary

def estimate_prediction_intervals(
    forecast,
    model_name,
    confidence=0.90
):
    """Estimate intervals using validation residuals."""

    if not 0 < confidence < 1:

        raise ValueError(
            "Confidence must be between 0 and 1."
        )

    path = (
        ML_REPORTS_DIR
        / "final_validation_predictions.csv"
    )

    validation = pd.read_csv(path)

    selected = validation[
        validation["model"] == model_name
    ].copy()

    if selected.empty:

        raise ValueError(
            "No validation predictions found."
        )

    errors = (
        selected[TARGET_COLUMN]
        - selected["predicted_orders"]
    )

    if not np.isfinite(errors).all():

        raise ValueError(
            "Invalid validation residuals."
        )

    alpha = 1 - confidence

    lower_error = float(
        errors.quantile(alpha / 2)
    )

    upper_error = float(
        errors.quantile(1 - alpha / 2)
    )

    result = forecast.copy()

    result["lower_bound"] = (
        result["predicted_orders"]
        + lower_error
    ).clip(lower=0)

    result["upper_bound"] = (
        result["predicted_orders"]
        + upper_error
    ).clip(lower=0)

    interval_metadata = {

        "method": "empirical_validation_residuals",

        "nominal_coverage": confidence,

        "calibration_samples": len(errors),

        "lower_residual_quantile": lower_error,

        "upper_residual_quantile": upper_error
    }

    return result, interval_metadata

def calculate_interval_coverage(comparison):

    inside_interval = (

        (
            comparison[TARGET_COLUMN]
            >= comparison["lower_bound"]
        )

        &

        (
            comparison[TARGET_COLUMN]
            <= comparison["upper_bound"]
        )
    )

    coverage = (
        inside_interval.mean() * 100
    )

    average_width = (

        comparison["upper_bound"]
        - comparison["lower_bound"]

    ).mean()

    return {

        "actual_coverage_pct": float(
            coverage
        ),

        "average_interval_width": float(
            average_width
        ),

        "covered_days": int(
            inside_interval.sum()
        ),

        "total_days": len(comparison)
    }

def save_forecast_plots(
    comparison,
    residuals
):

    dates = comparison[DATE_COLUMN]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=comparison["upper_bound"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=comparison["lower_bound"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(59,130,246,0.18)",
            name="Estimated 90% interval"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=comparison[TARGET_COLUMN],
            mode="lines+markers",
            name="Actual demand"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=comparison["predicted_orders"],
            mode="lines+markers",
            name="Predicted demand"
        )
    )

    fig.update_layout(
        title="Final Holdout: Actual vs Forecast",
        xaxis_title="Date",
        yaxis_title="Daily orders",
        template="plotly_white",
        hovermode="x unified"
    )

    fig.write_html(
        str(
            ML_PLOTS_DIR
            / "final_holdout_forecast.html"
        ),
        include_plotlyjs="directory"
    )

    residual_fig = go.Figure()

    residual_fig.add_trace(
        go.Bar(
            x=residuals[DATE_COLUMN],
            y=residuals["residual"],
            name="Residual",
            marker_color=np.where(
                residuals["residual"] >= 0,
                "#2563eb",
                "#ef4444"
            ).tolist()
        )
    )

    residual_fig.add_hline(
        y=0,
        line_dash="dash"
    )

    residual_fig.update_layout(
        title="Final Holdout Residual Analysis",
        xaxis_title="Date",
        yaxis_title="Actual minus predicted",
        template="plotly_white"
    )

    residual_fig.write_html(
        str(
            ML_PLOTS_DIR
            / "final_holdout_residuals.html"
        ),
        include_plotlyjs="directory"
    )

    histogram = go.Figure(
        go.Histogram(
            x=residuals["residual"],
            nbinsx=15
        )
    )

    histogram.update_layout(
        title="Forecast Error Distribution",
        xaxis_title="Residual",
        yaxis_title="Frequency",
        template="plotly_white"
    )

    histogram.write_html(
        str(
            ML_PLOTS_DIR
            / "residual_distribution.html"
        ),
        include_plotlyjs="directory"
    )

def run_final_evaluation():

    history = load_demand_data()

    validate_demand_data(history)

    selection = load_selected_model()

    train, test = split_final_holdout(
        history
    )

    print("\nFINAL HOLDOUT SPLIT\n")

    print(f"Training rows: {len(train)}")

    print(f"Test rows: {len(test)}")

    print(
        "Training period:",
        train[DATE_COLUMN].min(),
        "to",
        train[DATE_COLUMN].max()
    )

    print(
        "Test period:",
        test[DATE_COLUMN].min(),
        "to",
        test[DATE_COLUMN].max()
    )

    candidates = {

        "naive": {
            "type": "baseline",
            "model": "naive"
        },

        "seasonal_naive": {
            "type": "baseline",
            "model": "seasonal_naive"
        },

        selection["model_name"]: (
            selection["specification"]
        )
    }

    results = []

    selected_forecast = None

    for name, specification in candidates.items():

        forecast = generate_forecast(
            train,
            specification,
            horizon=len(test)
        )

        metrics, comparison = (
            evaluate_predictions(
                test,
                forecast
            )
        )

        results.append({
            "model": name,
            **metrics
        })

        if name == selection["model_name"]:

            selected_forecast = forecast.copy()

    leaderboard = pd.DataFrame(results)

    print("\nFINAL TEST METRICS\n")

    print(
        leaderboard.round(2)
        .to_string(index=False)
    )

    interval_forecast, interval_metadata = (
        estimate_prediction_intervals(
            selected_forecast,
            selection["model_name"]
        )
    )

    test_metrics, comparison = (
        evaluate_predictions(
            test,
            interval_forecast
        )
    )

    coverage = calculate_interval_coverage(
        comparison
    )

    residuals, residual_summary = (
        analyze_residuals(comparison)
    )

    summary = {

        "model_name": selection["model_name"],

        "specification": selection["specification"],

        "training_rows": len(train),

        "test_rows": len(test),

        "training_end": str(
            train[DATE_COLUMN].max()
        ),

        "test_start": str(
            test[DATE_COLUMN].min()
        ),

        "test_end": str(
            test[DATE_COLUMN].max()
        ),

        "validation_metrics": (
            selection["validation_metrics"]
        ),

        "test_metrics": {

            key: float(value)

            for key, value in test_metrics.items()
        },

        "prediction_interval": {
            **interval_metadata,
            **coverage
        },

        "residual_analysis": residual_summary,

        "final_test_evaluated": True
    }

    leaderboard.to_csv(
        ML_REPORTS_DIR
        / "final_test_metrics.csv",
        index=False
    )

    residuals.to_csv(
        ML_REPORTS_DIR
        / "final_test_predictions.csv",
        index=False
    )

    with open(
        ML_REPORTS_DIR
        / "final_evaluation.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    save_forecast_plots(
        comparison,
        residuals
    )

    print("\nFINAL EVALUATION SUMMARY\n")

    print(
        json.dumps(summary, indent=4)
    )

    print(
        f"\nReports saved to: {ML_REPORTS_DIR}"
    )

    print(
        f"Plots saved to: {ML_PLOTS_DIR}"
    )

    return summary


if __name__ == "__main__":

    run_final_evaluation()
