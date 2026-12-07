
import numpy as np
import pandas as pd

from ml.anomaly_dataset import (
    load_anomaly_data,
    validate_anomaly_data,
    ANOMALY_REPORTS_DIR,
)

from config.anomaly_config import (
    LOOKBACK_WEEKS,
    MIN_HISTORY_WEEKS,
    Z_SCORE_THRESHOLD,
    MONITORED_METRICS,
)


def detect_statistical_anomalies(
    df,
    metric,
    lookback_weeks=LOOKBACK_WEEKS,
    min_history=MIN_HISTORY_WEEKS,
    threshold=Z_SCORE_THRESHOLD
):

    if metric not in df.columns:

        raise ValueError(
            f"Unknown metric: {metric}"
        )

    if not 2 <= min_history <= lookback_weeks:

        raise ValueError(
            "Invalid historical window."
        )

    if threshold <= 0:

        raise ValueError(
            "Threshold must be positive."
        )

    result = df[
        ["demand_date", metric]
    ].copy()

    result["demand_date"] = pd.to_datetime(
        result["demand_date"]
    )

    result = result.sort_values(
        "demand_date"
    ).reset_index(drop=True)

    if result["demand_date"].duplicated().any():

        raise ValueError(
            "Duplicate dates detected."
        )

    result["day_of_week"] = (
        result["demand_date"].dt.day_of_week
    )

    grouped = result.groupby(
        "day_of_week"
    )[metric]

    result["expected_value"] = grouped.transform(

        lambda series: series.shift(1).rolling(

            window=lookback_weeks,

            min_periods=min_history

        ).mean()
    )

    result["historical_std"] = grouped.transform(

        lambda series: series.shift(1).rolling(

            window=lookback_weeks,

            min_periods=min_history

        ).std(ddof=0)
    )

    result["deviation"] = (

        result[metric]

        - result["expected_value"]
    )

    valid_std = result[
        "historical_std"
    ].where(
        result["historical_std"] > 0
    )

    result["z_score"] = (

        result["deviation"]

        / valid_std
    )

    valid_expected = result[
        "expected_value"
    ].where(
        result["expected_value"] != 0
    )

    result["deviation_pct"] = (

        100.0

        * result["deviation"]

        / valid_expected
    )

    result["lower_bound"] = (

        result["expected_value"]

        - threshold * result["historical_std"]

    ).clip(lower=0)

    result["upper_bound"] = (

        result["expected_value"]

        + threshold * result["historical_std"]
    )

    if metric == "cancellation_rate":

        result["upper_bound"] = (
            result["upper_bound"].clip(upper=100)
        )

    result["is_scorable"] = (

        result[metric].notna()

        & result["z_score"].notna()

        & np.isfinite(result["z_score"])
    )

    result["is_anomaly"] = (

        result["is_scorable"]

        & (
            result["z_score"].abs()
            >= threshold
        )
    )

    result["direction"] = np.select(

        [

            result["is_anomaly"]
            & (result["deviation"] > 0),

            result["is_anomaly"]
            & (result["deviation"] < 0),

            ~result["is_scorable"]
        ],

        [
            "spike",
            "drop",
            "not_scored"
        ],

        default="normal"
    )

    result["severity"] = np.select(

        [

            result["is_anomaly"]
            & (result["z_score"].abs() >= 5),

            result["is_anomaly"]
            & (result["z_score"].abs() >= 4),

            result["is_anomaly"],

            ~result["is_scorable"]
        ],

        [
            "critical",
            "high",
            "medium",
            "not_scored"
        ],

        default="normal"
    )

    result["metric"] = metric

    result = result.rename(
        columns={
            metric: "actual_value"
        }
    )

    return result

def run_anomaly_detection():

    df = load_anomaly_data()

    validate_anomaly_data(df)

    all_results = []

    summary_rows = []

    for metric in MONITORED_METRICS:

        result = detect_statistical_anomalies(
            df,
            metric
        )

        all_results.append(result)

        anomalies = result[
            result["is_anomaly"]
        ]

        scored_count = int(
            result["is_scorable"].sum()
        )

        anomaly_count = len(anomalies)

        summary_rows.append({

            "metric": metric,

            "total_observations": len(result),

            "scored_observations": scored_count,

            "unscored_observations": (
                len(result) - scored_count
            ),

            "anomaly_count": anomaly_count,

            "spikes": int(
                (anomalies["direction"] == "spike").sum()
            ),

            "drops": int(
                (anomalies["direction"] == "drop").sum()
            ),

            "critical_anomalies": int(
                (anomalies["severity"] == "critical").sum()
            ),

            "anomaly_rate_pct": (

                round(
                    100.0 * anomaly_count / scored_count,
                    2
                )

                if scored_count > 0 else None
            )
        })

    results = pd.concat(
        all_results,
        ignore_index=True
    )

    events = results[
        results["is_anomaly"]
    ].copy()

    events["absolute_z_score"] = (
        events["z_score"].abs()
    )

    events = events.sort_values(
        "absolute_z_score",
        ascending=False
    )

    summary = pd.DataFrame(
        summary_rows
    )

    results.to_csv(

        ANOMALY_REPORTS_DIR
        / "statistical_anomaly_scores.csv",

        index=False
    )

    events.to_csv(

        ANOMALY_REPORTS_DIR
        / "statistical_anomaly_events.csv",

        index=False
    )

    summary.to_csv(

        ANOMALY_REPORTS_DIR
        / "statistical_anomaly_summary.csv",

        index=False
    )

    print("\nSTATISTICAL ANOMALY SUMMARY\n")

    print(
        summary.to_string(index=False)
    )

    print("\nTOP 15 ANOMALY EVENTS\n")

    columns = [

        "demand_date",

        "metric",

        "actual_value",

        "expected_value",

        "deviation_pct",

        "z_score",

        "direction",

        "severity"
    ]

    display_events = events[columns].head(15).copy()

    numeric_columns = display_events.select_dtypes(
        include="number"
    ).columns

    display_events[numeric_columns] = (
        display_events[numeric_columns].round(2)
    )

    print(
        display_events.to_string(index=False)
    )

    print(
        f"\nTotal anomaly events: {len(events)}"
    )

    print(
        f"Reports saved to: {ANOMALY_REPORTS_DIR}"
    )

    return results, events, summary


if __name__ == "__main__":

    run_anomaly_detection()
