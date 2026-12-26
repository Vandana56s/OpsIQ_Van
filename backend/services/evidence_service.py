import math


def create_evidence(
    evidence_id,
    category,
    statement,
    source
):

    return {
        "evidence_id": evidence_id,
        "category": category,
        "statement": statement,
        "source": source
    }

def format_percentage_change(value):

    if value is None:
        return "unavailable"

    if not math.isfinite(value):
        return "unavailable"

    return f"{value:+.2f}%"


def build_kpi_evidence(rca):

    summary = rca["business_summary"]

    evidence = []

    metrics = [
        ("E001", "total_orders", "Total orders"),
        ("E002", "gmv", "Delivered GMV"),
        (
            "E003",
            "average_order_value",
            "Average order value"
        )
    ]

    for evidence_id, metric, label in metrics:

        comparison = summary[metric]

        change = format_percentage_change(
            comparison.get("change_pct")
        )

        statement = (
            f"{label} changed by {change} "
            "relative to the baseline."
        )

        if change == "unavailable":

            statement = (
                f"The percentage change in {label} "
                "could not be calculated."
            )

        evidence.append(
            create_evidence(
                evidence_id=evidence_id,
                category=metric,
                statement=statement,
                source=f"business_summary.{metric}"
            )
        )

    cancellation = summary["cancellation_rate"]

    pp_change = cancellation.get(
        "percentage_point_change"
    )

    if (
        pp_change is not None
        and math.isfinite(pp_change)
    ):

        evidence.append(
            create_evidence(
                evidence_id="E004",
                category="cancellation_rate",
                statement=(
                    "Cancellation rate changed by "
                    f"{pp_change:+.2f} percentage "
                    "points relative to the baseline."
                ),
                source=(
                    "business_summary.cancellation_rate"
                )
            )
        )

    return evidence


def build_driver_evidence(rca):

    summary = rca["business_summary"]

    driver = summary.get(
        "gmv_primary_driver"
    )

    if isinstance(driver, dict):

        driver = (
            driver.get("driver")
            or driver.get("name")
            or driver.get("factor")
        )

    if not isinstance(driver, str):

        return []

    driver_labels = {
        "delivered_order_volume":
            "delivered order volume",

        "average_order_value":
            "average order value"
    }

    label = driver_labels.get(driver)

    if label is None:

        return []

    return [
        create_evidence(
            evidence_id="E005",
            category="gmv_driver",
            statement=(
                f"The dominant measured contributor "
                f"to the GMV change was {label}."
            ),
            source=(
                "business_summary.gmv_primary_driver"
            )
        )
    ]

def build_event_evidence(rca):

    context = rca.get(
        "event_context",
        {}
    )

    events = context.get(
        "events",
        []
    )

    evidence = []

    for index, event in enumerate(
        events,
        start=1
    ):

        name = event.get("event")

        if not name:
            continue

        evidence.append(
            create_evidence(
                evidence_id=f"EV{index:03d}",
                category="calendar_event",
                statement=(
                    f"{name} was recorded on the "
                    "analysis date. This association "
                    "does not establish causation."
                ),
                source="event_context.events"
            )
        )

    return evidence


def build_recommendation_evidence(rca):

    recommendations = rca.get(
        "recommendations",
        []
    )

    evidence = []

    for index, recommendation in enumerate(
        recommendations,
        start=1
    ):

        action = recommendation.get(
            "recommended_action"
        )

        if not action:
            continue

        priority = recommendation.get(
            "priority",
            "unspecified"
        )

        evidence.append(
            create_evidence(
                evidence_id=f"R{index:03d}",
                category="recommendation",
                statement=(
                    f"Suggested action ({priority} "
                    f"priority): {action}"
                ),
                source=(
                    "recommendations."
                    + recommendation.get(
                        "rule_id",
                        "unknown"
                    )
                )
            )
        )

    return evidence


def build_evidence_catalog(rca):

    if rca.get("status") != "success":

        raise ValueError(
            "A successful RCA result is required."
        )

    evidence = []

    evidence.extend(
        build_kpi_evidence(rca)
    )

    evidence.extend(
        build_driver_evidence(rca)
    )

    evidence.extend(
        build_event_evidence(rca)
    )

    evidence.extend(
        build_recommendation_evidence(rca)
    )

    evidence_ids = [
        item["evidence_id"]
        for item in evidence
    ]

    if len(evidence_ids) != len(set(evidence_ids)):

        raise ValueError(
            "Duplicate evidence IDs detected."
        )

    return evidence


class EvidenceValidationError(ValueError):

    pass


def validate_evidence_selection(
    selected_ids,
    evidence_catalog
):

    evidence_map = {
        item["evidence_id"]: item
        for item in evidence_catalog
    }

    if len(selected_ids) != len(set(selected_ids)):

        raise EvidenceValidationError(
            "Duplicate evidence IDs selected."
        )

    unknown_ids = [
        evidence_id
        for evidence_id in selected_ids
        if evidence_id not in evidence_map
    ]

    if unknown_ids:

        raise EvidenceValidationError(
            f"Unknown evidence IDs: {unknown_ids}"
        )

    return [
        evidence_map[evidence_id]
        for evidence_id in selected_ids
    ]
