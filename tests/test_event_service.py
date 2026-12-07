import pytest

from backend.services.event_service import (
    get_event_context,
    interpret_event_context,
    analyze_with_event_context,
)


def test_black_friday():

    result = get_event_context("2017-11-24")

    names = [
        event["event"]
        for event in result["events"]
    ]

    assert "Black Friday" in names


def test_black_friday_weekend():

    result = get_event_context("2017-11-25")

    names = [
        event["event"]
        for event in result["events"]
    ]

    assert "Black Friday Weekend" in names


def test_cyber_monday():

    result = get_event_context("2017-11-27")

    names = [
        event["event"]
        for event in result["events"]
    ]

    assert "Cyber Monday" in names


def test_brazilian_public_holiday():

    result = get_event_context("2017-09-07")

    assert result["is_public_holiday"]


def test_normal_business_day():

    result = get_event_context("2017-08-16")

    assert not result["has_known_event"]


def test_weekend():

    result = get_event_context("2017-11-25")

    assert result["is_weekend"]


def test_invalid_date():

    with pytest.raises(ValueError):

        get_event_context("invalid_date")


def test_event_interpretation():

    context = get_event_context("2017-11-24")

    comparison = {
        "change_pct": 561.42,
        "direction": "increase"
    }

    result = interpret_event_context(
        context,
        comparison
    )

    assert result["classification"] == (
        "event_associated"
    )


def test_no_causal_claim():

    context = get_event_context("2017-11-24")

    result = interpret_event_context(
        context,
        {
            "change_pct": 561.42,
            "direction": "increase"
        }
    )

    assert not result[
        "causal_relationship_confirmed"
    ]


def test_integrated_event_analysis():

    result = analyze_with_event_context(
        "2017-11-24"
    )

    assert result["status"] == "success"

    assert result["event_context"][
        "has_known_event"
    ]

    assert result["event_interpretation"][
        "classification"
    ] == "event_associated"