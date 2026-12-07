import json
import math

import pandas as pd

from backend.services.database import get_connection

from backend.services.rca_service import (
    analyze_business_date,
)

from config.rca_config import (
    RCA_REPORTS_DIR,
    RCA_TOP_DRIVERS,
    RCA_BASELINE_WEEKS,
)


SEGMENT_EXPRESSIONS = {
    "category": "COALESCE(p.category, 'unknown')",
    "region": "COALESCE(o.customer_state, 'unknown')",
    "seller": "COALESCE(i.seller_id, 'unknown')",
}


def fetch_segment_gmv(conn, dates, dimension):

    if dimension not in SEGMENT_EXPRESSIONS:
        raise ValueError(
            f"Unsupported dimension: {dimension}"
        )

    dates = [
        pd.Timestamp(day).date()
        for day in dates
    ]

    if not dates:
        raise ValueError("No dates supplied.")

    if len(set(dates)) != len(dates):
        raise ValueError("Duplicate dates supplied.")

    placeholders = ", ".join(
        ["?"] * len(dates)
    )

    segment_expression = SEGMENT_EXPRESSIONS[
        dimension
    ]

    query = f"""
        SELECT
            o.order_date AS demand_date,

            {segment_expression} AS segment,

            SUM(i.price) AS gmv,

            COUNT(*) AS item_count,

            COUNT(DISTINCT i.order_id)
                AS delivered_orders

        FROM clean.order_items i

        JOIN analytics.order_summary o
            ON i.order_id = o.order_id

        LEFT JOIN clean.products p
            ON i.product_id = p.product_id

        WHERE o.is_delivered = TRUE

            AND o.order_date IN ({placeholders})

        GROUP BY 1, 2

        ORDER BY 1, 2
    """

    return conn.execute(
        query,
        dates
    ).df()
def aggregate_segments(df, number_of_days):

    if number_of_days <= 0:
        raise ValueError(
            "Number of days must be positive."
        )

    result = (
        df.groupby("segment", as_index=False)
        .agg(
            gmv=("gmv", "sum"),
            item_count=("item_count", "sum"),
            delivered_orders=(
                "delivered_orders", "sum"
            ),
        )
    )

    metrics = [
        "gmv",
        "item_count",
        "delivered_orders",
    ]

    for metric in metrics:

        result[metric] = (
            result[metric] / number_of_days
        )

    return result

def calculate_segment_contributions(
    actual,
    baseline
):

    result = actual.merge(
        baseline,
        on="segment",
        how="outer",
        suffixes=("_actual", "_baseline"),
        validate="one_to_one"
    )

    numeric_columns = [
        "gmv_actual",
        "gmv_baseline",
        "item_count_actual",
        "item_count_baseline",
        "delivered_orders_actual",
        "delivered_orders_baseline",
    ]

    result[numeric_columns] = (
        result[numeric_columns].fillna(0.0)
    )

    result["gmv_change"] = (
        result["gmv_actual"]
        - result["gmv_baseline"]
    )

    denominator = result[
        "gmv_baseline"
    ].replace(0, float("nan"))

    result["gmv_change_pct"] = (
        100 * result["gmv_change"]
        / denominator
    )

    result["absolute_change"] = (
        result["gmv_change"].abs()
    )

    gross_movement = result[
        "absolute_change"
    ].sum()

    result["contribution_share_pct"] = (
        100 * result["absolute_change"]
        / gross_movement
        if gross_movement > 0
        else 0.0
    )

    result["direction"] = "stable"

    result.loc[
        result["gmv_change"] > 0,
        "direction"
    ] = "positive"

    result.loc[
        result["gmv_change"] < 0,
        "direction"
    ] = "negative"

    result["segment_status"] = "existing"

    result.loc[
        (result["gmv_baseline"] == 0)
        & (result["gmv_actual"] > 0),
        "segment_status"
    ] = "newly_active"

    result.loc[
        (result["gmv_baseline"] > 0)
        & (result["gmv_actual"] == 0),
        "segment_status"
    ] = "inactive"

    return result.sort_values(
        ["absolute_change", "segment"],
        ascending=[False, True]
    ).reset_index(drop=True)
def validate_reconciliation(
    contributions,
    actual_gmv,
    baseline_gmv
):

    segment_actual = float(
        contributions["gmv_actual"].sum()
    )

    segment_baseline = float(
        contributions["gmv_baseline"].sum()
    )

    segment_change = float(
        contributions["gmv_change"].sum()
    )

    expected_change = (
        actual_gmv - baseline_gmv
    )

    checks = {
        "actual_gmv": math.isclose(
            segment_actual,
            actual_gmv,
            rel_tol=1e-9,
            abs_tol=1e-6
        ),

        "baseline_gmv": math.isclose(
            segment_baseline,
            baseline_gmv,
            rel_tol=1e-9,
            abs_tol=1e-6
        ),

        "gmv_change": math.isclose(
            segment_change,
            expected_change,
            rel_tol=1e-9,
            abs_tol=1e-6
        ),
    }

    if not all(checks.values()):

        raise ValueError(
            f"Segment reconciliation failed: {checks}"
        )

    return {
        "passed": True,
        "checks": checks,
        "segment_actual_gmv": segment_actual,
        "segment_baseline_gmv": segment_baseline,
        "segment_gmv_change": segment_change,
        "expected_gmv_change": expected_change,
        "reconciliation_error": (
            expected_change - segment_change
        ),
    }


def summarize_contributions(
    contributions,
    top_n=RCA_TOP_DRIVERS
):

    if top_n <= 0:
        raise ValueError(
            "top_n must be positive."
        )

    positive = contributions.loc[
        contributions["gmv_change"] > 0
    ].sort_values(
        "gmv_change",
        ascending=False
    )

    negative = contributions.loc[
        contributions["gmv_change"] < 0
    ].sort_values(
        "gmv_change",
        ascending=True
    )

    def to_records(df):

        selected = df[
            [
                "segment",
                "gmv_actual",
                "gmv_baseline",
                "gmv_change",
                "gmv_change_pct",
                "contribution_share_pct",
                "segment_status",
            ]
        ].copy()

        numeric = selected.select_dtypes(
            include="number"
        ).columns

        selected[numeric] = (
            selected[numeric].round(2)
        )

        return json.loads(
            selected.to_json(orient="records")
        )

    positive_movement = float(
        positive["gmv_change"].sum()
    )

    negative_movement = float(
        negative["gmv_change"].sum()
    )

    return {
        "total_segments": len(contributions),

        "positive_segments": len(positive),

        "negative_segments": len(negative),

        "stable_segments": int(
            (contributions["gmv_change"] == 0).sum()
        ),

        "newly_active_segments": int(
            (
                contributions["segment_status"]
                == "newly_active"
            ).sum()
        ),

        "inactive_segments": int(
            (
                contributions["segment_status"]
                == "inactive"
            ).sum()
        ),

        "total_positive_movement": round(
            positive_movement, 2
        ),

        "total_negative_movement": round(
            negative_movement, 2
        ),

        "net_gmv_change": round(
            positive_movement + negative_movement,
            2
        ),

        "top_positive_drivers": to_records(
            positive.head(top_n)
        ),

        "top_negative_drivers": to_records(
            negative.head(top_n)
        ),
    }



def analyze_business_segments(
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

        rca = {
            **rca,
            "limitations": list(rca["limitations"])
        }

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

    actual_gmv = rca[
        "actual_metrics"
    ]["gmv"]

    baseline_gmv = rca[
        "baseline_metrics"
    ]["gmv"]

    segment_results = {}

    with get_connection() as conn:

        for dimension in SEGMENT_EXPRESSIONS:

            actual_data = fetch_segment_gmv(
                conn,
                [target],
                dimension
            )

            baseline_data = fetch_segment_gmv(
                conn,
                baseline_dates,
                dimension
            )

            actual = aggregate_segments(
                actual_data,
                number_of_days=1
            )

            baseline = aggregate_segments(
                baseline_data,
                number_of_days=len(
                    baseline_dates
                )
            )

            contributions = (
                calculate_segment_contributions(
                    actual,
                    baseline
                )
            )

            reconciliation = (
                validate_reconciliation(
                    contributions,
                    actual_gmv,
                    baseline_gmv
                )
            )

            summary = summarize_contributions(
                contributions,
                top_n=top_n
            )

            segment_results[dimension] = {
                "summary": summary,
                "reconciliation": reconciliation,
            }

            output_path = (
                RCA_REPORTS_DIR
                / f"{target}_{dimension}_contributions.csv"
            )

            contributions.to_csv(
                output_path,
                index=False
            )

    rca["segment_analysis"] = segment_results

    rca["limitations"].extend([
        "Each dimension independently explains GMV change.",
        "Contributions across dimensions must not be added.",
        "Order counts across categories and sellers may overlap.",
        "Newly active means absent from the selected baseline.",
        "Segment attribution does not establish causal effects.",
    ])

    return rca


if __name__ == "__main__":

    result = analyze_business_segments(
        "2017-11-24"
    )

    output_path = (
        RCA_REPORTS_DIR
        / "segment_rca_2017-11-24.json"
    )

    with output_path.open("w") as file:

        json.dump(
            result,
            file,
            indent=4,
            allow_nan=False
        )

    for dimension, data in result[
        "segment_analysis"
    ].items():

        print(
            f"\n{dimension.upper()} ANALYSIS"
        )

        summary = data["summary"]

        print(
            "Total segments:",
            summary["total_segments"]
        )

        print(
            "Net GMV change:",
            summary["net_gmv_change"]
        )

        print(
            "Reconciliation:",
            data["reconciliation"]["passed"]
        )

        print("\nTOP POSITIVE DRIVERS\n")

        print(
            pd.DataFrame(
                summary["top_positive_drivers"]
            ).to_string(index=False)
        )

        print("\nTOP NEGATIVE DRIVERS\n")

        print(
            pd.DataFrame(
                summary["top_negative_drivers"]
            ).to_string(index=False)
        )

    print(
        f"\nReport saved to: {output_path}"
    )
