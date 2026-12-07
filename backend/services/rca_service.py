import json
import math

import pandas as pd

from backend.services.database import (
    get_connection,
)

from config.ml_config import (
    DATA_START_DATE,
    DATA_END_DATE,
)

from config.rca_config import (
    RCA_REPORTS_DIR,
    RCA_BASELINE_WEEKS,
    RCA_MIN_BASELINE_DAYS,
    RCA_CURRENCY,
)


def get_baseline_dates(
    target_date,
    weeks=RCA_BASELINE_WEEKS
):

    if weeks <= 0:
        raise ValueError(
            "Baseline weeks must be positive."
        )

    target = pd.Timestamp(target_date).normalize()

    if pd.isna(target):
        raise ValueError("Invalid target date.")

    return [
        target - pd.Timedelta(weeks=week)
        for week in range(weeks, 0, -1)
    ]
def fetch_daily_metrics(conn, dates):

    dates = [
        pd.Timestamp(day).date()
        for day in dates
    ]

    if not dates:
        raise ValueError("No dates supplied.")

    placeholders = ", ".join(
        ["?"] * len(dates)
    )

    query = f"""
        SELECT
            order_date AS demand_date,

            COUNT(*) AS total_orders,

            COUNT(*) FILTER (
                WHERE is_delivered
            ) AS delivered_orders,

            COUNT(*) FILTER (
                WHERE is_cancelled
            ) AS cancelled_orders,

            COUNT(*) FILTER (
                WHERE is_delivered
                AND merchandise_value IS NOT NULL
            ) AS eligible_delivered_orders,

            COALESCE(
                SUM(delivered_gmv), 0
            ) AS gmv

        FROM analytics.order_summary

        WHERE order_date IN ({placeholders})

        GROUP BY order_date

        ORDER BY order_date
    """

    df = conn.execute(
        query,
        dates
    ).df()

    df["demand_date"] = pd.to_datetime(
        df["demand_date"]
    )

    return df
def calculate_period_metrics(df):

    if df.empty:
        raise ValueError(
            "No observations available."
        )

    days = len(df)

    total_orders = float(
        df["total_orders"].sum()
    )

    delivered_orders = float(
        df["delivered_orders"].sum()
    )

    cancelled_orders = float(
        df["cancelled_orders"].sum()
    )

    eligible_orders = float(
        df["eligible_delivered_orders"].sum()
    )

    gmv = float(df["gmv"].sum())

    return {
        "days": days,

        "total_orders": total_orders / days,

        "delivered_orders": delivered_orders / days,

        "cancelled_orders": cancelled_orders / days,

        "eligible_delivered_orders": (
            eligible_orders / days
        ),

        "gmv": gmv / days,

        "average_order_value": (
            gmv / eligible_orders
            if eligible_orders > 0
            else None
        ),

        "cancellation_rate": (
            100 * cancelled_orders / total_orders
            if total_orders > 0
            else None
        ),

        "delivery_rate": (
            100 * delivered_orders / total_orders
            if total_orders > 0
            else None
        ),
    }
def compare_metric(
    actual,
    baseline,
    is_rate=False
):

    if actual is None or baseline is None:

        return {
            "actual": actual,
            "baseline": baseline,
            "absolute_change": None,
            "change_pct": None,
            "percentage_point_change": None,
            "direction": "unavailable",
        }

    actual = float(actual)
    baseline = float(baseline)

    difference = actual - baseline

    change_pct = (
        100 * difference / baseline
        if baseline != 0
        else None
    )

    if math.isclose(
        actual,
        baseline,
        rel_tol=1e-9,
        abs_tol=1e-9
    ):
        direction = "stable"

    elif difference > 0:
        direction = "increase"

    else:
        direction = "decrease"

    return {
        "actual": actual,

        "baseline": baseline,

        "absolute_change": difference,

        "change_pct": change_pct,

        "percentage_point_change": (
            difference if is_rate else None
        ),

        "direction": direction,
    }


def compare_business_metrics(
    actual,
    baseline
):

    metrics = [
        "total_orders",
        "delivered_orders",
        "cancelled_orders",
        "eligible_delivered_orders",
        "gmv",
        "average_order_value",
        "cancellation_rate",
        "delivery_rate",
    ]

    return {
        metric: compare_metric(

            actual[metric],

            baseline[metric],

            is_rate=metric in {
                "cancellation_rate",
                "delivery_rate"
            }
        )

        for metric in metrics
    }

def decompose_gmv(actual, baseline):

    n0 = float(
        baseline["eligible_delivered_orders"]
    )

    n1 = float(
        actual["eligible_delivered_orders"]
    )

    a0 = baseline["average_order_value"]

    a1 = actual["average_order_value"]

    if a0 is None or a1 is None:

        return {
            "status": "unavailable",
            "reason": "AOV is unavailable."
        }

    volume_effect = (
        (n1 - n0) * (a0 + a1) / 2
    )

    aov_effect = (
        (a1 - a0) * (n0 + n1) / 2
    )

    total_change = (
        actual["gmv"] - baseline["gmv"]
    )

    explained_change = (
        volume_effect + aov_effect
    )

    reconciliation_error = (
        total_change - explained_change
    )

    if not math.isclose(
        total_change,
        explained_change,
        rel_tol=1e-9,
        abs_tol=1e-6
    ):

        raise ValueError(
            "GMV decomposition failed reconciliation."
        )

    drivers = [
        {
            "driver": "delivered_order_volume",
            "contribution": volume_effect,
        },
        {
            "driver": "average_order_value",
            "contribution": aov_effect,
        }
    ]

    gross_driver_movement = sum(
        abs(driver["contribution"])
        for driver in drivers
    )

    for driver in drivers:

        driver["absolute_contribution_share_pct"] = (

            100 * abs(driver["contribution"])
            / gross_driver_movement

            if gross_driver_movement > 0
            else 0.0
        )

        driver["direction"] = (

            "positive"
            if driver["contribution"] > 0

            else "negative"
            if driver["contribution"] < 0

            else "neutral"
        )

    drivers.sort(
        key=lambda driver: abs(
            driver["contribution"]
        ),
        reverse=True
    )

    return {
        "status": "success",

        "method": "symmetric_two_factor",

        "total_gmv_change": total_change,

        "volume_effect": volume_effect,

        "aov_effect": aov_effect,

        "explained_change": explained_change,

        "reconciliation_error": (
            reconciliation_error
        ),

        "ranked_drivers": drivers,
    }

def analyze_business_date(
    target_date,
    baseline_weeks=RCA_BASELINE_WEEKS
):

    target = pd.Timestamp(
        target_date
    ).normalize()

    if pd.isna(target):

        raise ValueError("Invalid target date.")

    if not (
        pd.Timestamp(DATA_START_DATE)
        <= target
        <= pd.Timestamp(DATA_END_DATE)
    ):

        raise ValueError(
            "Target date outside supported "
            "historical period."
        )

    baseline_dates = get_baseline_dates(
        target,
        baseline_weeks
    )

    if min(baseline_dates) < pd.Timestamp(
        DATA_START_DATE
    ):

        raise ValueError(
            "Insufficient reliable baseline history."
        )

    with get_connection() as conn:

        actual_df = fetch_daily_metrics(
            conn,
            [target]
        )

        baseline_df = fetch_daily_metrics(
            conn,
            baseline_dates
        )

    if len(actual_df) != 1:

        raise ValueError(
            "Target observation unavailable."
        )

    if (
        len(baseline_df)
        != len(baseline_dates)

        or len(baseline_df)
        < RCA_MIN_BASELINE_DAYS
    ):

        raise ValueError(
            "Incomplete baseline observations."
        )

    actual = calculate_period_metrics(
        actual_df
    )

    baseline = calculate_period_metrics(
        baseline_df
    )

    comparison = compare_business_metrics(
        actual,
        baseline
    )

    decomposition = decompose_gmv(
        actual,
        baseline
    )

    return {
        "status": "success",

        "analysis_date": str(target.date()),

        "historical_demo": True,

        "currency": RCA_CURRENCY,

        "baseline_method": (
            "previous_same_weekdays"
        ),

        "baseline_dates": [
            str(day.date())
            for day in baseline_dates
        ],

        "actual_metrics": actual,

        "baseline_metrics": baseline,

        "kpi_comparison": comparison,

        "gmv_decomposition": decomposition,

        "limitations": [
            "Historical Olist dataset.",
            "GMV excludes freight.",
            "Delivery outcomes are retrospective.",
            "Attribution does not establish causality."
        ]
    }


if __name__ == "__main__":

    result = analyze_business_date(
        "2017-11-24"
    )

    output_path = (
        RCA_REPORTS_DIR
        / "rca_2017-11-24.json"
    )

    with output_path.open("w") as file:

        json.dump(
            result,
            file,
            indent=4,
            allow_nan=False
        )

    print(
        json.dumps(
            result,
            indent=4,
            allow_nan=False
        )
    )

    print(
        f"\nReport saved to: {output_path}"
    )
