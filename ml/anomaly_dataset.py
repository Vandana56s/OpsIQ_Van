
import pandas as pd

from backend.services.database import get_connection

from config.settings import REPORTS_DIR

from config.anomaly_config import (
    ANOMALY_START_DATE,
    ANOMALY_END_DATE,
    MONITORED_METRICS,
    MIN_RATE_DENOMINATOR,
)


ANOMALY_REPORTS_DIR = (
    REPORTS_DIR / "anomalies"
)

ANOMALY_REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def load_anomaly_data():

    query = """
        SELECT
            order_date AS demand_date,

            COUNT(*) AS total_orders,

            COUNT(*) FILTER (
                WHERE is_delivered
            ) AS delivered_orders,

            COUNT(*) FILTER (
                WHERE is_cancelled
            ) AS cancelled_orders,

            COALESCE(
                SUM(delivered_gmv),
                0
            ) AS gmv,

            COUNT(*) FILTER (
                WHERE is_delivered
                AND merchandise_value IS NOT NULL
            ) AS eligible_delivered_orders,

            100.0 * COUNT(*) FILTER (
                WHERE is_cancelled
            ) / NULLIF(
                COUNT(*),
                0
            ) AS cancellation_rate,

            SUM(delivered_gmv) / NULLIF(
                COUNT(*) FILTER (
                    WHERE is_delivered
                    AND merchandise_value IS NOT NULL
                ),
                0
            ) AS average_order_value

        FROM analytics.order_summary

        WHERE order_date BETWEEN ? AND ?

        GROUP BY order_date

        ORDER BY order_date
    """

    with get_connection() as conn:

        df = conn.execute(
            query,
            [
                ANOMALY_START_DATE,
                ANOMALY_END_DATE
            ]
        ).df()

    df["demand_date"] = pd.to_datetime(
        df["demand_date"]
    )

    for metric in MONITORED_METRICS:

        df[metric] = pd.to_numeric(
            df[metric],
            errors="raise"
        ).astype(float)

    df.loc[
        df["total_orders"] < MIN_RATE_DENOMINATOR,
        "cancellation_rate"
    ] = float("nan")

    df["day_of_week"] = (
        df["demand_date"].dt.day_of_week
    )

    return df


def validate_anomaly_data(df):

    if df.empty:

        raise ValueError(
            "Anomaly dataset is empty."
        )

    if df["demand_date"].isna().any():

        raise ValueError(
            "Missing dates detected."
        )

    if df["demand_date"].duplicated().any():

        raise ValueError(
            "Duplicate dates detected."
        )

    expected_dates = pd.date_range(
        start=ANOMALY_START_DATE,
        end=ANOMALY_END_DATE,
        freq="D"
    )

    actual_dates = pd.DatetimeIndex(
        df["demand_date"]
    )

    if not actual_dates.equals(expected_dates):

        raise ValueError(
            "Unexpected or missing calendar dates."
        )

    if (df["total_orders"] <= 0).any():

        raise ValueError(
            "Non-positive order volume detected."
        )

    if (df["gmv"] < 0).any():

        raise ValueError(
            "Negative GMV detected."
        )

    rates = df["cancellation_rate"].dropna()

    if not rates.between(0, 100).all():

        raise ValueError(
            "Invalid cancellation rate."
        )

    print("PASS: Anomaly dataset validation")


def prepare_anomaly_dataset():

    df = load_anomaly_data()

    validate_anomaly_data(df)

    path = (
        ANOMALY_REPORTS_DIR
        / "daily_business_kpis.csv"
    )

    df.to_csv(
        path,
        index=False
    )

    print("\nANOMALY DATASET\n")

    print(f"Total rows: {len(df)}")

    print(
        df.head(10).to_string(index=False)
    )

    print("\nKPI STATISTICS\n")

    print(
        df[list(MONITORED_METRICS)]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nMISSING VALUES\n")

    print(
        df.isna().sum().to_string()
    )

    print(f"\nDataset saved to: {path}")

    return df


if __name__ == "__main__":

    prepare_anomaly_dataset()
