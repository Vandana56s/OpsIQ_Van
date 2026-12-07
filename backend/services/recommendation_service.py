import json

from backend.services.event_service import (
    analyze_with_event_context,
)

from backend.services.cancellation_service import (
    analyze_cancellations,
)

from config.rca_config import (
    RCA_REPORTS_DIR,
)

from config.recommendation_config import (
    GMV_CHANGE_THRESHOLD,
    DEMAND_CHANGE_THRESHOLD,
    AOV_CHANGE_THRESHOLD,
    CANCELLATION_CHANGE_THRESHOLD_PP,
    MIN_CANCELLED_ORDERS_FOR_ESCALATION,
    MIN_RELIABLE_REGION_ORDERS,
    TOP_RECOMMENDATIONS,
    PRIORITY_ORDER,
)


def create_recommendation(
    rule_id,
    category,
    priority,
    title,
    action,
    evidence,
    owner,
    limitation=None
):

    if priority not in PRIORITY_ORDER:
        raise ValueError("Invalid priority.")

    return {
        "rule_id": rule_id,
        "category": category,
        "priority": priority,
        "title": title,
        "recommended_action": action,
        "evidence": evidence,
        "suggested_owner": owner,
        "limitation": limitation,
        "source": "deterministic_business_rule",
        "requires_human_review": True,
    }
def generate_gmv_recommendations(rca):

    recommendations = []

    comparison = rca["kpi_comparison"]

    gmv_change = comparison["gmv"]["change_pct"]

    if gmv_change is None:
        return recommendations

    decomposition = rca["gmv_decomposition"]

    event_context = rca["event_context"]

    if gmv_change >= GMV_CHANGE_THRESHOLD:

        recommendations.append(
            create_recommendation(
                rule_id="GMV_001",
                category="gmv",
                priority="medium",
                title="Material GMV increase",
                action=(
                    "Review positive category and regional "
                    "contributors and assess whether "
                    "additional capacity is required."
                ),
                evidence={
                    "gmv_change_pct": gmv_change,
                    "known_event": event_context[
                        "has_known_event"
                    ],
                    "gmv_decomposition": decomposition,
                },
                owner="Business Operations",
                limitation=(
                    "Historical GMV growth may not "
                    "represent sustainable demand."
                )
            )
        )

    elif gmv_change <= -GMV_CHANGE_THRESHOLD:

        recommendations.append(
            create_recommendation(
                rule_id="GMV_002",
                category="gmv",
                priority="high",
                title="Material GMV decline",
                action=(
                    "Investigate negative category and "
                    "regional contributions and review "
                    "order volume and average order value."
                ),
                evidence={
                    "gmv_change_pct": gmv_change,
                    "gmv_decomposition": decomposition,
                },
                owner="Business Analytics",
                limitation=(
                    "GMV attribution does not establish "
                    "the underlying business cause."
                )
            )
        )

    return recommendations
def generate_demand_recommendations(rca):

    recommendations = []

    demand = rca["kpi_comparison"]["total_orders"]

    change = demand["change_pct"]

    if change is None:
        return recommendations

    if change >= DEMAND_CHANGE_THRESHOLD:

        recommendations.append(
            create_recommendation(
                rule_id="DEMAND_001",
                category="demand",
                priority="medium",
                title="Demand surge",
                action=(
                    "Review seller capacity, inventory "
                    "availability and fulfilment readiness "
                    "for similar future demand events."
                ),
                evidence={
                    "actual_orders": demand["actual"],
                    "baseline_orders": demand["baseline"],
                    "change_pct": change,
                },
                owner="Supply and Operations",
                limitation=(
                    "Inventory and seller capacity "
                    "data are unavailable."
                )
            )
        )

    elif change <= -DEMAND_CHANGE_THRESHOLD:

        recommendations.append(
            create_recommendation(
                rule_id="DEMAND_002",
                category="demand",
                priority="medium",
                title="Demand decline",
                action=(
                    "Review regional demand trends and "
                    "investigate traffic, availability "
                    "and conversion performance."
                ),
                evidence={
                    "actual_orders": demand["actual"],
                    "baseline_orders": demand["baseline"],
                    "change_pct": change,
                },
                owner="Growth Analytics",
                limitation=(
                    "Traffic and conversion funnel "
                    "data are unavailable."
                )
            )
        )

    return recommendations
def generate_aov_recommendations(rca):

    aov = rca["kpi_comparison"][
        "average_order_value"
    ]

    change = aov["change_pct"]

    if change is None:
        return []

    if change > -AOV_CHANGE_THRESHOLD:
        return []

    return [
        create_recommendation(
            rule_id="AOV_001",
            category="average_order_value",
            priority="medium",
            title="Average order value decline",
            action=(
                "Review category mix, product prices "
                "and available promotion records "
                "to investigate lower basket value."
            ),
            evidence={
                "actual_aov": aov["actual"],
                "baseline_aov": aov["baseline"],
                "change_pct": change,
            },
            owner="Commercial Analytics",
            limitation=(
                "Promotion and discount records "
                "are unavailable."
            )
        )
    ]

def generate_cancellation_recommendations(
    cancellation
):

    recommendations = []

    comparison = cancellation[
        "cancellation_comparison"
    ]

    change_pp = comparison[
        "percentage_point_change"
    ]

    cancelled_orders = cancellation[
        "actual_cancelled_orders"
    ]

    total_orders = cancellation[
        "actual_total_orders"
    ]

    if change_pp is None:
        return recommendations

    if change_pp < CANCELLATION_CHANGE_THRESHOLD_PP:
        return recommendations

    low_volume = (
        cancelled_orders
        < MIN_CANCELLED_ORDERS_FOR_ESCALATION
        or total_orders
        < MIN_RELIABLE_REGION_ORDERS
    )

    if low_volume:

        priority = "medium"

        title = (
            "Cancellation increase with limited evidence"
        )

        action = (
            "Review individual cancelled orders and "
            "monitor subsequent observations before "
            "escalating a systemic operational issue."
        )

    else:

        priority = "high"

        title = "Material cancellation rate increase"

        action = (
            "Investigate cancellation incidents and "
            "review contributing regions with the "
            "operations team."
        )

    recommendations.append(
        create_recommendation(
            rule_id="CANCEL_001",
            category="cancellation",
            priority=priority,
            title=title,
            action=action,
            evidence={
                "actual_rate": comparison["actual"],
                "baseline_rate": comparison["baseline"],
                "change_pp": change_pp,
                "cancelled_orders": cancelled_orders,
                "total_orders": total_orders,
                "dominant_driver": cancellation[
                    "dominant_driver"
                ],
                "low_volume": low_volume,
            },
            owner="Operations and Customer Support",
            limitation=(
                "Cancellation reason codes are "
                "unavailable. Escalation thresholds "
                "are demonstration policies."
            )
        )
    )

    return recommendations
def generate_regional_recommendations(
    cancellation
):

    summary = cancellation["regional_summary"]

    drivers = summary["top_increasing_drivers"]

    if not drivers:
        return []

    reliable = [
        driver
        for driver in drivers
        if not driver["low_sample_size"]
        and driver["total_orders_actual"]
        >= MIN_RELIABLE_REGION_ORDERS
    ]

    if reliable:

        title = "Investigate regional cancellation drivers"

        action = (
            "Review cancellation incidents in the "
            "largest positive contributing regions."
        )

        selected = reliable[:3]

    else:

        title = "Regional cancellation evidence is limited"

        action = (
            "Review individual cancelled orders and "
            "collect additional regional observations "
            "before drawing regional conclusions."
        )

        selected = drivers[:3]

    return [
        create_recommendation(
            rule_id="REGION_001",
            category="regional_cancellation",
            priority="medium" if reliable else "low",
            title=title,
            action=action,
            evidence={
                "selected_regions": selected,
                "total_regions": summary[
                    "total_regions"
                ],
                "low_sample_regions": summary[
                    "low_sample_regions"
                ],
            },
            owner="Regional Operations",
            limitation=(
                "Regional contributions are descriptive "
                "and do not establish causality."
            )
        )
    ]
def generate_event_recommendations(rca):

    context = rca["event_context"]

    if not context["has_known_event"]:
        return []

    events = [
        event["event"]
        for event in context["events"]
    ]

    return [
        create_recommendation(
            rule_id="EVENT_001",
            category="commercial_event",
            priority="informational",
            title="Known calendar event identified",
            action=(
                "Include the calendar event in business "
                "reviews and compare performance with "
                "similar events when data is available."
            ),
            evidence={
                "events": events,
                "analysis_date": rca["analysis_date"],
                "gmv_change_pct": rca[
                    "kpi_comparison"
                ]["gmv"]["change_pct"],
            },
            owner="Business Planning",
            limitation=(
                "Calendar coincidence does not "
                "confirm promotional participation "
                "or causal impact."
            )
        )
    ]

def generate_recommendations(
    rca,
    cancellation,
    top_n=TOP_RECOMMENDATIONS
):

    if top_n <= 0:
        raise ValueError("top_n must be positive.")

    if (
        rca["analysis_date"]
        != cancellation["analysis_date"]
    ):
        raise ValueError("Analysis dates do not match.")

    if (
        rca["baseline_dates"]
        != cancellation["baseline_dates"]
    ):
        raise ValueError("Baseline dates do not match.")

    recommendations = []

    recommendations.extend(
        generate_gmv_recommendations(rca)
    )

    recommendations.extend(
        generate_demand_recommendations(rca)
    )

    recommendations.extend(
        generate_aov_recommendations(rca)
    )

    recommendations.extend(
        generate_cancellation_recommendations(
            cancellation
        )
    )

    recommendations.extend(
        generate_regional_recommendations(
            cancellation
        )
    )

    recommendations.extend(
        generate_event_recommendations(rca)
    )

    recommendations.sort(
        key=lambda item: (
            PRIORITY_ORDER[item["priority"]],
            item["rule_id"]
        )
    )

    return recommendations[:top_n]

def analyze_and_recommend(
    target_date,
    baseline_weeks=4,
    top_n=TOP_RECOMMENDATIONS
):

    rca = analyze_with_event_context(
        target_date,
        baseline_weeks=baseline_weeks
    )

    cancellation = analyze_cancellations(
        target_date,
        baseline_weeks=baseline_weeks
    )

    recommendations = generate_recommendations(
        rca,
        cancellation,
        top_n=top_n
    )

    priority_summary = {
        priority: sum(
            item["priority"] == priority
            for item in recommendations
        )
        for priority in PRIORITY_ORDER
    }

    return {
        "status": "success",
        "analysis_date": rca["analysis_date"],
        "historical_demo": True,
        "baseline_dates": rca["baseline_dates"],
        "recommendation_count": len(
            recommendations
        ),
        "priority_summary": priority_summary,
        "recommendations": recommendations,
        "limitations": [
            "Historical Olist dataset.",
            "Rules use demonstration business thresholds.",
            "Recommendations require human review.",
            "Recommendations are not causal conclusions.",
            "No business actions are executed automatically."
        ]
    }


if __name__ == "__main__":

    for target_date in [
        "2017-11-24",
        "2018-07-12"
    ]:

        result = analyze_and_recommend(
            target_date
        )

        output_path = (
            RCA_REPORTS_DIR
            / f"recommendations_{target_date}.json"
        )

        with output_path.open("w") as file:

            json.dump(
                result,
                file,
                indent=4,
                allow_nan=False
            )

        print(
            f"\nRECOMMENDATIONS: {target_date}\n"
        )

        print(
            "Total recommendations:",
            result["recommendation_count"]
        )

        print(
            "Priority summary:",
            result["priority_summary"]
        )

        for item in result["recommendations"]:

            print(
                f"\n[{item['priority'].upper()}] "
                f"{item['title']}"
            )

            print(
                "Action:",
                item["recommended_action"]
            )

            print(
                "Owner:",
                item["suggested_owner"]
            )

        print(f"\nReport saved to: {output_path}")
