
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from sklearn.ensemble import IsolationForest

from ml.anomaly_dataset import (
    load_anomaly_data,
    validate_anomaly_data,
    ANOMALY_REPORTS_DIR,
)

from ml.anomaly_detection import (
    detect_statistical_anomalies,
)

from ml.isolation_forest import (
    ISOLATION_FEATURES,
    build_isolation_features,
)

from config.anomaly_config import (
    MONITORED_METRICS,
    SYNTHETIC_SCENARIOS,
    SYNTHETIC_RANDOM_STATE,
    SYNTHETIC_SAMPLES_PER_SCENARIO,
    ISOLATION_TRAIN_WINDOW,
    ISOLATION_MIN_TRAIN_DAYS,
    ISOLATION_CONTAMINATION,
    ISOLATION_N_ESTIMATORS,
    ISOLATION_RANDOM_STATE,
    Z_SCORE_THRESHOLD,
)


def inject_anomaly(df, target_date, scenario):

    if scenario not in SYNTHETIC_SCENARIOS:

        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    result = df.copy(deep=True)

    target_date = pd.Timestamp(target_date)

    mask = (
        result["demand_date"] == target_date
    )

    if mask.sum() != 1:

        raise ValueError(
            "Target date must identify one row."
        )

    if scenario == "demand_spike":

        result.loc[mask, "total_orders"] *= 2.0

        result.loc[mask, "gmv"] *= 2.0

    elif scenario == "demand_drop":

        result.loc[mask, "total_orders"] *= 0.4

        result.loc[mask, "gmv"] *= 0.4

    elif scenario == "gmv_drop":

        result.loc[mask, "gmv"] *= 0.4

        result.loc[
            mask, "average_order_value"
        ] *= 0.4

    elif scenario == "cancellation_spike":

        result.loc[mask, "cancellation_rate"] = (

            result.loc[
                mask, "cancellation_rate"
            ] + 5.0

        ).clip(upper=100)

    elif scenario == "aov_spike":

        result.loc[
            mask, "average_order_value"
        ] *= 2.0

        result.loc[mask, "gmv"] *= 2.0

    elif scenario == "combined_deterioration":

        result.loc[mask, "total_orders"] *= 0.75

        result.loc[
            mask, "average_order_value"
        ] *= 0.8

        result.loc[mask, "gmv"] *= 0.6

        result.loc[mask, "cancellation_rate"] = (

            result.loc[
                mask, "cancellation_rate"
            ] + 2.0

        ).clip(upper=100)

    return result

def select_evaluation_dates(
    comparison,
    samples_per_scenario=SYNTHETIC_SAMPLES_PER_SCENARIO
):

    if samples_per_scenario <= 0:

        raise ValueError(
            "Sample count must be positive."
        )

    candidates = comparison.loc[

        comparison["detection_status"] == "neither",

        "demand_date"
    ]

    candidates = pd.to_datetime(
        candidates
    ).sort_values().unique()

    required = (

        len(SYNTHETIC_SCENARIOS)

        * samples_per_scenario
    )

    if len(candidates) < required:

        raise ValueError(
            "Insufficient evaluation dates."
        )

    rng = np.random.default_rng(
        SYNTHETIC_RANDOM_STATE
    )

    selected = rng.choice(

        candidates,

        size=required,

        replace=False
    )

    experiments = []

    position = 0

    for scenario in SYNTHETIC_SCENARIOS:

        for _ in range(samples_per_scenario):

            experiments.append({

                "scenario": scenario,

                "demand_date": pd.Timestamp(
                    selected[position]
                )
            })

            position += 1

    return pd.DataFrame(experiments)

def fit_historical_detector(
    original_features,
    target_date,
    training_end
):

    target_date = pd.Timestamp(target_date)

    training_end = pd.Timestamp(training_end)

    if pd.isna(training_end):

        raise ValueError(
            "Missing historical training cutoff."
        )

    if training_end >= target_date:

        raise ValueError(
            "Training cutoff must precede target."
        )

    history = original_features.loc[

        original_features["demand_date"]
        <= training_end

    ].tail(ISOLATION_TRAIN_WINDOW)

    training = history.dropna(
        subset=ISOLATION_FEATURES
    )

    if len(training) < ISOLATION_MIN_TRAIN_DAYS:

        raise ValueError(
            "Insufficient historical training data."
        )

    model = IsolationForest(

        n_estimators=ISOLATION_N_ESTIMATORS,

        contamination=ISOLATION_CONTAMINATION,

        random_state=ISOLATION_RANDOM_STATE,

        n_jobs=2
    )

    model.fit(
        training[ISOLATION_FEATURES]
    )

    return model


def score_observation(
    features,
    target_date,
    model
):

    target_date = pd.Timestamp(target_date)

    current = features.loc[

        features["demand_date"] == target_date,

        ISOLATION_FEATURES
    ]

    if len(current) != 1:

        raise ValueError(
            "Invalid target observation."
        )

    if not np.isfinite(
        current.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Target features are unavailable."
        )

    max_z_score = float(

        current.abs().max(axis=1).iloc[0]
    )

    decision_score = float(

        model.decision_function(current)[0]
    )

    isolation_score = -float(

        model.score_samples(current)[0]
    )

    statistical_flag = (

        max_z_score >= Z_SCORE_THRESHOLD
    )

    isolation_flag = decision_score < 0

    return {

        "max_absolute_z_score": max_z_score,

        "isolation_score": isolation_score,

        "decision_score": decision_score,

        "statistical_prediction": int(
            statistical_flag
        ),

        "isolation_prediction": int(
            isolation_flag
        ),

        "union_prediction": int(

            statistical_flag or isolation_flag
        ),

        "intersection_prediction": int(

            statistical_flag and isolation_flag
        )
    }

PREDICTION_COLUMNS = {

    "statistical": "statistical_prediction",

    "isolation_forest": "isolation_prediction",

    "union": "union_prediction",

    "intersection": "intersection_prediction",
}


def calculate_detection_metrics(
    y_true,
    y_pred
):

    y_true = np.asarray(y_true)

    y_pred = np.asarray(y_pred)

    if (

        y_true.shape != y_pred.shape

        or y_true.size == 0
    ):

        raise ValueError(
            "Invalid evaluation arrays."
        )

    if not (

        np.isin(y_true, [0, 1]).all()

        and np.isin(y_pred, [0, 1]).all()
    ):

        raise ValueError(
            "Labels must be binary."
        )

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        y_pred,

        labels=[0, 1]

    ).ravel()

    return {

        "true_positives": int(tp),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_negatives": int(tn),

        "precision": float(

            precision_score(

                y_true,

                y_pred,

                zero_division=0
            )
        ),

        "recall": float(

            recall_score(

                y_true,

                y_pred,

                zero_division=0
            )
        ),

        "f1_score": float(

            f1_score(

                y_true,

                y_pred,

                zero_division=0
            )
        ),

        "false_positive_rate": (

            float(fp / (fp + tn))

            if fp + tn > 0 else None
        )
    }


def evaluate_predictions(results):

    summary = []

    for method, column in PREDICTION_COLUMNS.items():

        metrics = calculate_detection_metrics(

            results["actual_label"],

            results[column]
        )

        summary.append({

            "method": method,

            **metrics
        })

    return pd.DataFrame(summary).sort_values(

        "f1_score",

        ascending=False
    ).reset_index(drop=True)

def run_anomaly_evaluation():

    df = load_anomaly_data()

    validate_anomaly_data(df)

    comparison = pd.read_csv(

        ANOMALY_REPORTS_DIR
        / "detection_comparison.csv",

        parse_dates=["demand_date"]
    )

    isolation_scores = pd.read_csv(

        ANOMALY_REPORTS_DIR
        / "isolation_scores.csv",

        parse_dates=[
            "demand_date",
            "training_end"
        ]
    ).set_index("demand_date")

    experiments = select_evaluation_dates(
        comparison
    )

    original_features = build_isolation_features(
        df
    )

    records = []

    model_cache = {}

    print("\nSYNTHETIC ANOMALY EVALUATION\n")

    for experiment in experiments.itertuples(
        index=False
    ):

        target_date = experiment.demand_date

        scenario = experiment.scenario

        training_end = isolation_scores.loc[

            target_date,

            "training_end"
        ]

        if training_end not in model_cache:

            model_cache[training_end] = (

                fit_historical_detector(

                    original_features,

                    target_date,

                    training_end
                )
            )

        model = model_cache[training_end]

        original_result = score_observation(

            original_features,

            target_date,

            model
        )

        records.append({

            "demand_date": target_date,

            "scenario": scenario,

            "observation_type": "original",

            "actual_label": 0,

            **original_result
        })

        modified = inject_anomaly(

            df,

            target_date,

            scenario
        )

        modified_features = build_isolation_features(
            modified
        )

        modified_result = score_observation(

            modified_features,

            target_date,

            model
        )

        records.append({

            "demand_date": target_date,

            "scenario": scenario,

            "observation_type": "injected",

            "actual_label": 1,

            **modified_result
        })

        print(

            f"{target_date.date()} | "

            f"{scenario:25s} | "

            f"Z-score: "

            f"{modified_result['statistical_prediction']} | "

            f"Isolation: "

            f"{modified_result['isolation_prediction']}"
        )

    results = pd.DataFrame(records)

    summary = evaluate_predictions(results)

    scenario_results = []

    for scenario, group in results.groupby(
        "scenario"
    ):

        metrics = evaluate_predictions(group)

        metrics["scenario"] = scenario

        scenario_results.append(metrics)

    scenario_summary = pd.concat(

        scenario_results,

        ignore_index=True
    )

    results.to_csv(

        ANOMALY_REPORTS_DIR
        / "synthetic_anomaly_predictions.csv",

        index=False
    )

    summary.to_csv(

        ANOMALY_REPORTS_DIR
        / "anomaly_evaluation_metrics.csv",

        index=False
    )

    scenario_summary.to_csv(

        ANOMALY_REPORTS_DIR
        / "anomaly_scenario_metrics.csv",

        index=False
    )

    print("\nOVERALL EVALUATION METRICS\n")

    print(

        summary.round(3).to_string(index=False)
    )

    print("\nSCENARIO RECALL\n")

    print(

        scenario_summary.pivot(

            index="scenario",

            columns="method",

            values="recall"

        ).round(3).to_string()
    )

    print(

        f"\nTotal experiments: {len(experiments)}"
    )

    print(

        f"Total evaluation observations: {len(results)}"
    )

    print(

        "\nWARNING: Synthetic evaluation with "

        "detector-selected presumed-normal controls. "

        "Metrics do not establish real-world accuracy."
    )

    return results, summary, scenario_summary


if __name__ == "__main__":

    run_anomaly_evaluation()
