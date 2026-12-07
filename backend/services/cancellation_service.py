import json
import math

import numpy as np
import pandas as pd

from backend.services.database import get_connection

from backend.services.rca_service import (
    analyze_business_date,
)

from config.rca_config import (
    RCA_REPORTS_DIR,
    RCA_BASELINE_WEEKS,
    RCA_TOP_DRIVERS,
)

from config.anomaly_config import (
    MIN_RATE_DENOMINATOR,
)


def fetch_regional_cancellations(conn, dates):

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
            COALESCE(
                customer_state, 'unknown'
            ) AS region,

            COUNT(*) AS total_orders,

            COUNT(*) FILTER (
                WHERE is_cancelled
            ) AS cancelled_orders

        FROM analytics.order_summary

        WHERE order_date IN ({placeholders})

        GROUP BY 1

        ORDER BY 1
    """

    return conn.execute(
        query,
        dates
    ).df()
def prepare_regional_comparison(
    actual,
    baseline
):

    result = actual.merge(
        baseline,
        on="region",
        how="outer",
        suffixes=("_actual", "_baseline"),
        validate="one_to_one"
    )

    columns = [
        "total_orders_actual",
        "total_orders_baseline",
        "cancelled_orders_actual",
        "cancelled_orders_baseline",
    ]

    result[columns] = (
        result[columns]
        .fillna(0)
        .astype(float)
    )

    actual_total = result[
        "total_orders_actual"
    ].sum()

    baseline_total = result[
        "total_orders_baseline"
    ].sum()

    if actual_total <= 0 or baseline_total <= 0:
        raise ValueError(
            "Insufficient order observations."
        )

    result["weight_actual"] = (
        result["total_orders_actual"]
        / actual_total
    )

    result["weight_baseline"] = (
        result["total_orders_baseline"]
        / baseline_total
    )

    for period in ["actual", "baseline"]:

        denominator = result[
            f"total_orders_{period}"
        ].replace(0, np.nan)

        result[f"rate_{period}"] = (
            100
            * result[f"cancelled_orders_{period}"]
            / denominator
        )

    result["low_sample_size"] = (
        (
            result["total_orders_actual"]
            < MIN_RATE_DENOMINATOR
        )
        |
        (
            result["total_orders_baseline"]
            < MIN_RATE_DENOMINATOR
        )
    )

    return result

def decompose_cancellation_rate(comparison):

    result = comparison.copy()

    r0 = result["rate_baseline"]
    r1 = result["rate_actual"]

    w0 = result["weight_baseline"]
    w1 = result["weight_actual"]

    # When a region is absent from one period,
    # use its observed rate from the other period
    # for decomposition purposes only.

    effective_r0 = r0.fillna(r1).fillna(0)

    effective_r1 = r1.fillna(r0).fillna(0)

    result["rate_effect_pp"] = (
        (w0 + w1)
        * (effective_r1 - effective_r0)
        / 2
    )

    result["mix_effect_pp"] = (
        (effective_r0 + effective_r1)
        * (w1 - w0)
        / 2
    )

    result["total_contribution_pp"] = (
        result["rate_effect_pp"]
        + result["mix_effect_pp"]
    )

    result["absolute_contribution"] = (
        result["total_contribution_pp"].abs()
    )

    result["rate_change_pp"] = r1 - r0

    result["direction"] = np.select(
        [
            result["total_contribution_pp"] > 1e-10,
            result["total_contribution_pp"] < -1e-10,
        ],
        [
            "increases_cancellation_rate",
            "decreases_cancellation_rate",
        ],
        default="neutral"
    )

    return result.sort_values(
        ["absolute_contribution", "region"],
        ascending=[False, True]
    ).reset_index(drop=True)
def validate_cancellation_reconciliation(
    contributions,
    actual_rate,
    baseline_rate
):

    rate_effect = float(
        contributions["rate_effect_pp"].sum()
    )

    mix_effect = float(
        contributions["mix_effect_pp"].sum()
    )

    expected_change = (
        actual_rate - baseline_rate
    )

    explained_change = (
        rate_effect + mix_effect
    )

    error = (
        expected_change - explained_change
    )

    if not math.isclose(
        expected_change,
        explained_change,
        rel_tol=1e-9,
        abs_tol=1e-8
    ):

        raise ValueError(
            "Cancellation decomposition "
            "failed reconciliation."
        )

    return {
        "passed": True,

        "actual_rate": actual_rate,

        "baseline_rate": baseline_rate,

        "total_change_pp": expected_change,

        "rate_effect_pp": rate_effect,

        "mix_effect_pp": mix_effect,

        "explained_change_pp": explained_change,

        "reconciliation_error": error,
    }

def summarize_cancellation_drivers(
    contributions,
    top_n=RCA_TOP_DRIVERS
):

    if top_n <= 0:
        raise ValueError(
            "top_n must be positive."
        )

    positive = contributions.loc[
        contributions["total_contribution_pp"] > 1e-10
    ].sort_values(
        "total_contribution_pp",
        ascending=False
    )

    negative = contributions.loc[
        contributions["total_contribution_pp"] < -1e-10
    ].sort_values(
        "total_contribution_pp",
        ascending=True
    )

    columns = [
        "region",
        "total_orders_actual",
        "total_orders_baseline",
        "cancelled_orders_actual",
        "cancelled_orders_baseline",
        "rate_actual",
        "rate_baseline",
        "rate_change_pp",
        "rate_effect_pp",
        "mix_effect_pp",
        "total_contribution_pp",
        "low_sample_size",
    ]

    def to_records(df):

        selected = df[columns].copy()

        numeric = selected.select_dtypes(
            include="number"
        ).columns

        selected[numeric] = (
            selected[numeric].round(4)
        )

        return json.loads(
            selected.to_json(
                orient="records"
            )
        )

    return {
        "total_regions": len(contributions),

        "increasing_regions": len(positive),

        "decreasing_regions": len(negative),

        "low_sample_regions": int(
            contributions["low_sample_size"].sum()
        ),

        "top_increasing_drivers": to_records(
            positive.head(top_n)
        ),

        "top_decreasing_drivers": to_records(
            negative.head(top_n)
        ),
    }

def analyze_cancellations(
    target_date,
    baseline_weeks=RCA_BASELINE_WEEKS,
    top_n=RCA_TOP_DRIVERS,
    rca=None
):

    if rca is None:

        rca = analyze_business_date(
            target_date,
            baseline_weeks=baseline_weeks
        )

    else:

        expected_date = str(
            pd.Timestamp(target_date).date()
        )

        if rca["analysis_date"] != expected_date:

            raise ValueError(
                "RCA analysis date mismatch."
            )

        if len(rca["baseline_dates"]) != baseline_weeks:

            raise ValueError(
                "RCA baseline window mismatch."
            )

    target = rca["analysis_date"]

    baseline_dates = rca["baseline_dates"]

    actual_metrics = rca["actual_metrics"]

    baseline_metrics = rca["baseline_metrics"]

    with get_connection() as conn:

        actual = fetch_regional_cancellations(
            conn,
            [target]
        )

        baseline = fetch_regional_cancellations(
            conn,
            baseline_dates
        )

    comparison = prepare_regional_comparison(
        actual,
        baseline
    )

    contributions = decompose_cancellation_rate(
        comparison
    )

    reconciliation = (
        validate_cancellation_reconciliation(
            contributions,

            actual_metrics["cancellation_rate"],

            baseline_metrics["cancellation_rate"]
        )
    )

    summary = summarize_cancellation_drivers(
        contributions,
        top_n=top_n
    )

    rate_effect = reconciliation[
        "rate_effect_pp"
    ]

    mix_effect = reconciliation[
        "mix_effect_pp"
    ]

    if math.isclose(
        abs(rate_effect),
        abs(mix_effect),
        abs_tol=1e-8
    ):

        dominant_driver = "balanced_or_neutral"

    elif abs(rate_effect) > abs(mix_effect):

        dominant_driver = "regional_rate_effect"

    else:

        dominant_driver = "regional_mix_effect"

    output_path = (
        RCA_REPORTS_DIR
        / f"{target}_cancellation_contributions.csv"
    )

    contributions.to_csv(
        output_path,
        index=False
    )

    return {
        "status": "success",

        "analysis_date": target,

        "historical_demo": True,

        "baseline_dates": baseline_dates,

        "actual_total_orders": (
            actual_metrics["total_orders"]
        ),

        "actual_cancelled_orders": (
            actual_metrics["cancelled_orders"]
        ),

        "baseline_average_daily_orders": (
            baseline_metrics["total_orders"]
        ),

        "baseline_average_daily_cancellations": (
            baseline_metrics["cancelled_orders"]
        ),

        "cancellation_comparison": (
            rca["kpi_comparison"]["cancellation_rate"]
        ),

        "decomposition": reconciliation,

        "dominant_driver": dominant_driver,

        "regional_summary": summary,

        "limitations": [
            "Historical retrospective analysis.",
            "Cancellation reason codes are unavailable.",
            "Regional attribution does not establish causality.",
            "Small samples may produce unstable rates.",
            "Regional baseline counts cover the full baseline period.",
            "Absent-period rates are imputed only for decomposition.",
            "The dominant driver is based on absolute net effect."
        ]
    }


if __name__ == "__main__":

    result = analyze_cancellations(
        "2018-07-12"
    )

    output_path = (
        RCA_REPORTS_DIR
        / "cancellation_rca_2018-07-12.json"
    )

    with output_path.open("w") as file:

        json.dump(
            result,
            file,
            indent=4,
            allow_nan=False
        )

    print(json.dumps(
        result,
        indent=4,
        allow_nan=False
    ))

    print(
        f"\nReport saved to: {output_path}"
    )
