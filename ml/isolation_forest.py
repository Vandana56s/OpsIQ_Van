
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest

from ml.anomaly_dataset import (
    load_anomaly_data,
    validate_anomaly_data,
    ANOMALY_REPORTS_DIR,
)

from ml.anomaly_detection import (
    detect_statistical_anomalies,
)

from config.anomaly_config import (
    MONITORED_METRICS,
    ISOLATION_N_ESTIMATORS,
    ISOLATION_CONTAMINATION,
    ISOLATION_MIN_TRAIN_DAYS,
    ISOLATION_TRAIN_WINDOW,
    ISOLATION_REFIT_INTERVAL,
    ISOLATION_RANDOM_STATE,
)


ISOLATION_FEATURES = [

    f"{metric}_z_score"

    for metric in MONITORED_METRICS
]


def build_isolation_features(df):

    features = df[
        ["demand_date"]
    ].copy()

    features["demand_date"] = pd.to_datetime(
        features["demand_date"]
    )

    features = features.sort_values(
        "demand_date"
    ).reset_index(drop=True)

    for metric in MONITORED_METRICS:

        result = detect_statistical_anomalies(
            df,
            metric
        )

        metric_features = result[
            ["demand_date", "z_score"]
        ].rename(
            columns={
                "z_score": f"{metric}_z_score"
            }
        )

        features = features.merge(

            metric_features,

            on="demand_date",

            how="left",

            validate="one_to_one"
        )

    features[ISOLATION_FEATURES] = (

        features[ISOLATION_FEATURES]

        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    features["features_available"] = (

        features[ISOLATION_FEATURES]

        .notna()

        .all(axis=1)
    )

    return features

def detect_isolation_anomalies(
    features,
    min_train_days=ISOLATION_MIN_TRAIN_DAYS,
    train_window=ISOLATION_TRAIN_WINDOW,
    refit_interval=ISOLATION_REFIT_INTERVAL,
    contamination=ISOLATION_CONTAMINATION
):

    if not 2 <= min_train_days <= train_window:

        raise ValueError(
            "Invalid training window."
        )

    if refit_interval <= 0:

        raise ValueError(
            "Refit interval must be positive."
        )

    if not 0 < contamination <= 0.5:

        raise ValueError(
            "Invalid contamination."
        )

    result = features.sort_values(
        "demand_date"
    ).reset_index(drop=True).copy()

    if result["demand_date"].duplicated().any():

        raise ValueError(
            "Duplicate dates detected."
        )

    result["anomaly_score"] = np.nan

    result["decision_score"] = np.nan

    result["is_scorable"] = False

    result["is_anomaly"] = False

    result["training_samples"] = 0

    result["training_end"] = pd.NaT

    model = None

    last_fit_index = None

    training_end = None

    training_samples = 0

    for index in range(len(result)):

        current = result.iloc[[index]]

        if not current["features_available"].iloc[0]:

            continue

        should_refit = (

            model is None

            or index - last_fit_index >= refit_interval
        )

        if should_refit:

            historical = result.iloc[

                max(0, index - train_window):index
            ]

            training = historical.dropna(
                subset=ISOLATION_FEATURES
            )

            if len(training) < min_train_days:

                continue

            X_train = training[
                ISOLATION_FEATURES
            ]

            model = IsolationForest(

                n_estimators=ISOLATION_N_ESTIMATORS,

                contamination=contamination,

                random_state=ISOLATION_RANDOM_STATE,

                n_jobs=2
            )

            model.fit(X_train)

            last_fit_index = index

            training_samples = len(training)

            training_end = training[
                "demand_date"
            ].max()

        X_current = current[
            ISOLATION_FEATURES
        ]

        decision = float(

            model.decision_function(
                X_current
            )[0]
        )

        anomaly_score = -float(

            model.score_samples(
                X_current
            )[0]
        )

        result.loc[index, "decision_score"] = (
            decision
        )

        result.loc[index, "anomaly_score"] = (
            anomaly_score
        )

        result.loc[index, "is_scorable"] = True

        result.loc[index, "is_anomaly"] = (
            decision < 0
        )

        result.loc[index, "training_samples"] = (
            training_samples
        )

        result.loc[index, "training_end"] = (
            training_end
        )

    return result

def compare_detection_methods(
    statistical_scores,
    isolation_scores
):

    daily_statistical = (

        statistical_scores

        .groupby("demand_date")

        .agg(

            statistical_anomaly=(
                "is_anomaly", "any"
            ),

            statistical_anomaly_count=(
                "is_anomaly", "sum"
            ),

            statistical_scored_metrics=(
                "is_scorable", "sum"
            )
        )

        .reset_index()
    )

    isolation = isolation_scores[
        [
            "demand_date",
            "is_scorable",
            "is_anomaly",
            "anomaly_score"
        ]
    ].rename(
        columns={

            "is_scorable": "isolation_scorable",

            "is_anomaly": "isolation_anomaly"
        }
    )

    comparison = daily_statistical.merge(

        isolation,

        on="demand_date",

        how="inner",

        validate="one_to_one"
    )

    comparison["comparable"] = (

        comparison["isolation_scorable"]

        & (
            comparison["statistical_scored_metrics"]
            == len(MONITORED_METRICS)
        )
    )

    comparison["detection_status"] = np.select(

        [

            ~comparison["comparable"],

            comparison["statistical_anomaly"]
            & comparison["isolation_anomaly"],

            comparison["statistical_anomaly"],

            comparison["isolation_anomaly"]
        ],

        [

            "not_comparable",

            "both_methods",

            "statistical_only",

            "isolation_only"
        ],

        default="neither"
    )

    return comparison

def run_isolation_detection():

    df = load_anomaly_data()

    validate_anomaly_data(df)

    features = build_isolation_features(df)

    scores = detect_isolation_anomalies(
        features
    )

    events = scores[
        scores["is_anomaly"]
    ].copy()

    events = events.sort_values(
        "anomaly_score",
        ascending=False
    )

    statistical_scores = pd.read_csv(

        ANOMALY_REPORTS_DIR
        / "statistical_anomaly_scores.csv",

        parse_dates=["demand_date"]
    )

    comparison = compare_detection_methods(

        statistical_scores,

        scores
    )

    features.to_csv(

        ANOMALY_REPORTS_DIR
        / "isolation_features.csv",

        index=False
    )

    scores.to_csv(

        ANOMALY_REPORTS_DIR
        / "isolation_scores.csv",

        index=False
    )

    events.to_csv(

        ANOMALY_REPORTS_DIR
        / "isolation_events.csv",

        index=False
    )

    comparison.to_csv(

        ANOMALY_REPORTS_DIR
        / "detection_comparison.csv",

        index=False
    )

    scored_count = int(
        scores["is_scorable"].sum()
    )

    print("\nISOLATION FOREST SUMMARY\n")

    print(f"Total observations: {len(scores)}")

    print(f"Scored observations: {scored_count}")

    print(
        f"Unscored observations: "
        f"{len(scores) - scored_count}"
    )

    print(f"Anomaly days: {len(events)}")

    if scored_count > 0:

        print(

            f"Anomaly rate: "

            f"{100 * len(events) / scored_count:.2f}%"
        )

    print("\nDETECTION METHOD COMPARISON\n")

    print(

        comparison["detection_status"]

        .value_counts()

        .to_string()
    )

    print("\nTOP 15 ISOLATION FOREST ANOMALIES\n")

    columns = [

        "demand_date",

        *ISOLATION_FEATURES,

        "anomaly_score",

        "decision_score"
    ]

    display_events = events[
        columns
    ].head(15).copy()

    numeric_columns = display_events.select_dtypes(
        include="number"
    ).columns

    display_events[numeric_columns] = (

        display_events[numeric_columns].round(3)
    )

    print(
        display_events.to_string(index=False)
    )

    print(
        f"\nReports saved to: {ANOMALY_REPORTS_DIR}"
    )

    return scores, events, comparison


if __name__ == "__main__":

    run_isolation_detection()
