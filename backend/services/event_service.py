import json

import holidays
import pandas as pd

from ml.features import add_calendar_features

from config.ml_config import HOLIDAY_COUNTRY


def get_event_context(target_date):

    target = pd.Timestamp(target_date).normalize()

    if pd.isna(target):
        raise ValueError("Invalid target date.")

    df = pd.DataFrame({
        "demand_date": [target]
    })

    features = add_calendar_features(df)

    row = features.iloc[0]

    events = []

    national_holidays = holidays.country_holidays(
        HOLIDAY_COUNTRY,
        years=target.year
    )

    holiday_name = national_holidays.get(
        target.date()
    )

    if holiday_name:
        events.append({
            "event": str(holiday_name),
            "event_type": "public_holiday",
            "source": "holiday_calendar"
        })

    commercial_events = {
        "is_black_friday": "Black Friday",
        "is_black_friday_weekend": "Black Friday Weekend",
        "is_cyber_monday": "Cyber Monday",
    }

    for feature, event_name in commercial_events.items():

        if bool(row[feature]):

            events.append({
                "event": event_name,
                "event_type": "commercial_event",
                "source": "calendar_rule"
            })

    return {
        "date": str(target.date()),
        "day_of_week": target.day_name(),
        "is_weekend": bool(row["is_weekend"]),
        "is_public_holiday": bool(holiday_name),
        "has_known_event": bool(events),
        "events": events,
        "limitations": [
            "Calendar coincidence does not establish causality.",
            "Seller-specific promotions are unavailable.",
            "Actual campaign participation is unknown."
        ]
    }
def interpret_event_context(
    event_context,
    gmv_comparison
):

    change_pct = gmv_comparison["change_pct"]

    direction = gmv_comparison["direction"]

    event_names = [
        event["event"]
        for event in event_context["events"]
    ]

    if event_context["has_known_event"]:

        classification = "event_associated"

        explanation = (
            f"GMV movement coincides with "
            f"{', '.join(event_names)}. "
            "The event may provide relevant "
            "commercial context."
        )

    else:

        classification = "no_known_event"

        explanation = (
            "No supported calendar event was "
            "identified for this date. Further "
            "business investigation is required."
        )

    return {
        "classification": classification,
        "gmv_direction": direction,
        "gmv_change_pct": change_pct,
        "associated_events": event_names,
        "explanation": explanation,
        "causal_relationship_confirmed": False
    }
from backend.services.segment_analysis import (
    analyze_business_segments,
)


def analyze_with_event_context(
    target_date,
    baseline_weeks=4,
    top_n=5
):

    result = analyze_business_segments(
        target_date,
        baseline_weeks=baseline_weeks,
        top_n=top_n
    )

    event_context = get_event_context(
        target_date
    )

    interpretation = interpret_event_context(
        event_context,
        result["kpi_comparison"]["gmv"]
    )

    result["event_context"] = event_context

    result["event_interpretation"] = (
        interpretation
    )

    return result


if __name__ == "__main__":

    result = analyze_with_event_context(
        "2017-11-24"
    )

    print("\nEVENT CONTEXT\n")

    print(json.dumps(
        result["event_context"],
        indent=4
    ))

    print("\nEVENT INTERPRETATION\n")

    print(json.dumps(
        result["event_interpretation"],
        indent=4
    ))
    