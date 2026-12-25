import json
import time

from backend.services.rca_service import (
    analyze_business_date,
)

from backend.services.segment_analysis import (
    analyze_business_segments,
)

from backend.services.cancellation_service import (
    analyze_cancellations,
)

from backend.services.event_service import (
    get_event_context,
    interpret_event_context,
)

from backend.services.recommendation_service import (
    generate_recommendations,
)

from config.rca_config import (
    RCA_REPORTS_DIR,
    RCA_BASELINE_WEEKS,
    RCA_TOP_DRIVERS,
)

from config.recommendation_config import (
    TOP_RECOMMENDATIONS,
    PRIORITY_ORDER,
)


def build_business_summary(rca, cancellation):

    comparison = rca["kpi_comparison"]

    decomposition = rca["gmv_decomposition"]

    cancellation_decomposition = (
        cancellation["decomposition"]
    )

    return {
        "total_orders": {
            "actual": comparison[
                "total_orders"
            ]["actual"],

            "baseline": comparison[
                "total_orders"
            ]["baseline"],

            "change_pct": comparison[
                "total_orders"
            ]["change_pct"],
        },

        "gmv": {
            "actual": comparison["gmv"]["actual"],

            "baseline": comparison["gmv"]["baseline"],

            "change_pct": comparison[
                "gmv"
            ]["change_pct"],

            "absolute_change": comparison[
                "gmv"
            ]["absolute_change"],
        },

        "average_order_value": comparison[
            "average_order_value"
        ],

        "cancellation_rate": comparison[
            "cancellation_rate"
        ],

        "gmv_primary_driver": (
            decomposition["ranked_drivers"][0]["driver"]
            if decomposition["status"] == "success"
            and decomposition["ranked_drivers"]
            else None
        ),

        "cancellation_primary_driver": (
            cancellation["dominant_driver"]
        ),

        "cancellation_rate_effect_pp": (
            cancellation_decomposition["rate_effect_pp"]
        ),

        "cancellation_mix_effect_pp": (
            cancellation_decomposition["mix_effect_pp"]
        ),
    }
def build_reliability_report(rca, cancellation):

    gmv_decomposition = rca["gmv_decomposition"]

    segment_checks = {
        dimension: data["reconciliation"]["passed"]

        for dimension, data
        in rca["segment_analysis"].items()
    }

    cancellation_check = cancellation[
        "decomposition"
    ]["passed"]

    regional_summary = cancellation[
        "regional_summary"
    ]

    total_regions = regional_summary[
        "total_regions"
    ]

    low_sample_regions = regional_summary[
        "low_sample_regions"
    ]

    low_sample_share = (
        100 * low_sample_regions / total_regions
        if total_regions > 0
        else None
    )

    warnings = []

    if low_sample_regions > 0:

        warnings.append(
            f"{low_sample_regions} of {total_regions} "
            "regions have limited sample sizes."
        )

    if cancellation["actual_cancelled_orders"] < 5:

        warnings.append(
            "Cancellation conclusions are based "
            "on fewer than five observed incidents."
        )

    if gmv_decomposition["status"] != "success":

        warnings.append(
            "GMV decomposition is unavailable."
        )

    warnings.append(
        "Results describe historical observations "
        "and do not establish causality."
    )

    all_checks_passed = (
        gmv_decomposition["status"] == "success"
        and all(segment_checks.values())
        and cancellation_check
    )

    return {
        "all_reconciliation_checks_passed": (
            all_checks_passed
        ),

        "gmv_decomposition_available": (
            gmv_decomposition["status"] == "success"
        ),

        "segment_reconciliation": segment_checks,

        "cancellation_reconciliation": (
            cancellation_check
        ),

        "total_regions": total_regions,

        "low_sample_regions": low_sample_regions,

        "low_sample_region_share_pct": (
            low_sample_share
        ),

        "warnings": warnings,

        "causal_relationship_confirmed": False,
    }

def run_unified_rca(
    target_date,
    baseline_weeks=RCA_BASELINE_WEEKS,
    top_drivers=RCA_TOP_DRIVERS,
    top_recommendations=TOP_RECOMMENDATIONS,
    include_details=True
):

    if top_drivers <= 0:
        raise ValueError(
            "top_drivers must be positive."
        )

    if top_recommendations <= 0:
        raise ValueError(
            "top_recommendations must be positive."
        )

    start_time = time.perf_counter()

    # 1. Calculate base KPIs once

    base_rca = analyze_business_date(
        target_date,
        baseline_weeks=baseline_weeks
    )

    # 2. Segment attribution

    rca = analyze_business_segments(
        target_date,
        baseline_weeks=baseline_weeks,
        top_n=top_drivers,
        rca=base_rca
    )

    # 3. Event awareness

    event_context = get_event_context(
        target_date
    )

    rca["event_context"] = event_context

    rca["event_interpretation"] = (
        interpret_event_context(
            event_context,
            rca["kpi_comparison"]["gmv"]
        )
    )

    # 4. Cancellation diagnostics

    cancellation = analyze_cancellations(
        target_date,
        baseline_weeks=baseline_weeks,
        top_n=top_drivers,
        rca=base_rca
    )

    # 5. Business recommendations

    recommendations = generate_recommendations(
        rca,
        cancellation,
        top_n=top_recommendations
    )

    # 6. Reliability assessment

    reliability = build_reliability_report(
        rca,
        cancellation
    )

    # 7. Business summary

    summary = build_business_summary(
        rca,
        cancellation
    )

    priority_summary = {
        priority: sum(
            item["priority"] == priority
            for item in recommendations
        )

        for priority in PRIORITY_ORDER
    }

    result = {
        "status": "success",

        "tool_name": "business_root_cause_analysis",

        "schema_version": "1.0",

        "analysis_date": rca["analysis_date"],

        "historical_demo": True,

        "currency": rca["currency"],

        "baseline_method": rca["baseline_method"],

        "baseline_dates": rca["baseline_dates"],

        "business_summary": summary,

        "event_context": event_context,

        "event_interpretation": (
            rca["event_interpretation"]
        ),

        "reliability": reliability,

        "recommendation_count": len(
            recommendations
        ),

        "priority_summary": priority_summary,

        "recommendations": recommendations,

        "limitations": list(dict.fromkeys(
            rca["limitations"]
            + cancellation["limitations"]
            + [
                "Recommendations use demonstration policies.",
                "Recommendations require human review.",
                "No actions are executed automatically."
            ]
        )),
    }

    if include_details:

        result["detailed_analysis"] = {
            "kpi_comparison": rca["kpi_comparison"],

            "gmv_decomposition": (
                rca["gmv_decomposition"]
            ),

            "segment_analysis": (
                rca["segment_analysis"]
            ),

            "cancellation_analysis": cancellation,
        }

    result["execution_time_ms"] = round(
        (time.perf_counter() - start_time) * 1000,
        2
    )

    return result
def get_rca_tool_response(
    target_date,
    baseline_weeks=RCA_BASELINE_WEEKS
):

    result = run_unified_rca(
        target_date,

        baseline_weeks=baseline_weeks,

        top_drivers=3,

        top_recommendations=5,

        include_details=True
    )

    details = result.pop("detailed_analysis")

    result["segment_drivers"] = {
        dimension: {
            "positive": data["summary"][
                "top_positive_drivers"
            ],

            "negative": data["summary"][
                "top_negative_drivers"
            ],
        }

        for dimension, data
        in details["segment_analysis"].items()
    }

    cancellation_summary = details[
        "cancellation_analysis"
    ]["regional_summary"]

    result["cancellation_drivers"] = {
        "increasing": cancellation_summary[
            "top_increasing_drivers"
        ],

        "decreasing": cancellation_summary[
            "top_decreasing_drivers"
        ],
    }

    result["gmv_decomposition"] = (
        details["gmv_decomposition"]
    )

    return result
if __name__ == "__main__":

    for target_date in [
        "2017-11-24",
        "2018-07-12"
    ]:

        result = run_unified_rca(
            target_date
        )

        output_path = (
            RCA_REPORTS_DIR
            / f"unified_rca_{target_date}.json"
        )

        with output_path.open("w") as file:

            json.dump(
                result,
                file,
                indent=4,
                allow_nan=False
            )

        print(f"\nUNIFIED RCA: {target_date}")

        print("\nBUSINESS SUMMARY")

        print(json.dumps(
            result["business_summary"],
            indent=4
        ))

        print("\nRELIABILITY")

        print(json.dumps(
            result["reliability"],
            indent=4
        ))

        print("\nRECOMMENDATIONS")

        for item in result["recommendations"]:

            print(
                f"[{item['priority'].upper()}] "
                f"{item['title']}"
            )

        print(
            "\nExecution time:",
            result["execution_time_ms"],
            "ms"
        )

        print(
            "Report saved to:",
            output_path
        )

