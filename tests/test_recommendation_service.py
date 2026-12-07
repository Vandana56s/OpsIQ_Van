
import pytest

from backend.services.recommendation_service import (
    create_recommendation,
    generate_gmv_recommendations,
    generate_demand_recommendations,
    generate_aov_recommendations,
    generate_cancellation_recommendations,
    generate_regional_recommendations,
    generate_event_recommendations,
    generate_recommendations,
    analyze_and_recommend,
)

from config.recommendation_config import (
    PRIORITY_ORDER,
)


@pytest.fixture
def cancellation_data():

    return {
        "analysis_date": "2018-07-12",
        "baseline_dates": ["2018-07-05"],
        "actual_cancelled_orders": 3,
        "actual_total_orders": 124,
        "dominant_driver": "regional_rate_effect",

        "cancellation_comparison": {
            "actual": 2.42,
            "baseline": 0.23,
            "percentage_point_change": 2.19,
        },

        "regional_summary": {
            "total_regions": 25,
            "low_sample_regions": 25,
            "top_increasing_drivers": [
                {
                    "region": "GO",
                    "low_sample_size": True,
                    "total_orders_actual": 4,
                }
            ],
        },
    }


@pytest.fixture
def rca_data():

    return {
        "analysis_date": "2018-07-12",
        "baseline_dates": ["2018-07-05"],

        "kpi_comparison": {
            "gmv": {
                "change_pct": 30
            },
            "total_orders": {
                "actual": 124,
                "baseline": 221,
                "change_pct": -43.89,
            },
            "average_order_value": {
                "actual": 130,
                "baseline": 150,
                "change_pct": -13.33,
            },
        },

        "gmv_decomposition": {
            "status": "success"
        },

        "event_context": {
            "has_known_event": False,
            "events": [],
        },
    }


def test_invalid_priority():

    with pytest.raises(ValueError):

        create_recommendation(
            rule_id="TEST",
            category="test",
            priority="invalid",
            title="Test",
            action="Test",
            evidence={},
            owner="Test",
        )


def test_gmv_increase(rca_data):

    result = generate_gmv_recommendations(
        rca_data
    )

    assert result[0]["rule_id"] == "GMV_001"


def test_gmv_decline(rca_data):

    rca_data["kpi_comparison"][
        "gmv"
    ]["change_pct"] = -30

    result = generate_gmv_recommendations(
        rca_data
    )

    assert result[0]["priority"] == "high"


def test_demand_decline(rca_data):

    result = generate_demand_recommendations(
        rca_data
    )

    assert result[0]["rule_id"] == "DEMAND_002"


def test_aov_decline(rca_data):

    result = generate_aov_recommendations(
        rca_data
    )

    assert result[0]["rule_id"] == "AOV_001"


def test_low_volume_cancellation(
    cancellation_data
):

    result = (
        generate_cancellation_recommendations(
            cancellation_data
        )
    )

    assert result[0]["priority"] == "medium"

    assert result[0]["evidence"]["low_volume"]


def test_high_volume_cancellation(
    cancellation_data
):

    cancellation_data[
        "actual_cancelled_orders"
    ] = 10

    cancellation_data[
        "cancellation_comparison"
    ]["actual"] = 100 * 10 / 124

    cancellation_data[
        "cancellation_comparison"
    ]["percentage_point_change"] = (
        100 * 10 / 124 - 0.23
    )

    result = (
        generate_cancellation_recommendations(
            cancellation_data
        )
    )

    assert result[0]["priority"] == "high"


def test_small_cancellation_change(
    cancellation_data
):

    cancellation_data[
        "cancellation_comparison"
    ]["percentage_point_change"] = 0.1

    result = (
        generate_cancellation_recommendations(
            cancellation_data
        )
    )

    assert result == []


def test_low_sample_regions(
    cancellation_data
):

    result = generate_regional_recommendations(
        cancellation_data
    )

    assert result[0]["priority"] == "low"


def test_no_known_event(rca_data):

    result = generate_event_recommendations(
        rca_data
    )

    assert result == []


def test_known_event(rca_data):

    rca_data["event_context"] = {
        "has_known_event": True,
        "events": [
            {"event": "Black Friday"}
        ],
    }

    result = generate_event_recommendations(
        rca_data
    )

    assert result[0]["rule_id"] == "EVENT_001"


def test_priority_sorting(
    rca_data,
    cancellation_data
):

    result = generate_recommendations(
        rca_data,
        cancellation_data
    )

    priorities = [
        PRIORITY_ORDER[item["priority"]]
        for item in result
    ]

    assert priorities == sorted(priorities)


def test_recommendation_limit(
    rca_data,
    cancellation_data
):

    result = generate_recommendations(
        rca_data,
        cancellation_data,
        top_n=2
    )

    assert len(result) == 2


def test_date_mismatch(
    rca_data,
    cancellation_data
):

    cancellation_data[
        "analysis_date"
    ] = "2018-07-13"

    with pytest.raises(ValueError):

        generate_recommendations(
            rca_data,
            cancellation_data
        )


def test_baseline_mismatch(
    rca_data,
    cancellation_data
):

    cancellation_data[
        "baseline_dates"
    ] = ["2018-06-28"]

    with pytest.raises(ValueError):

        generate_recommendations(
            rca_data,
            cancellation_data
        )


def test_real_black_friday():

    result = analyze_and_recommend(
        "2017-11-24"
    )

    rule_ids = [
        item["rule_id"]
        for item in result["recommendations"]
    ]

    assert result["status"] == "success"

    assert "EVENT_001" in rule_ids

    assert "DEMAND_001" in rule_ids

    assert "AOV_001" in rule_ids


def test_real_cancellation_case():

    result = analyze_and_recommend(
        "2018-07-12"
    )

    cancellation_rules = [
        item
        for item in result["recommendations"]
        if item["rule_id"] == "CANCEL_001"
    ]

    assert len(cancellation_rules) == 1

    assert cancellation_rules[0][
        "priority"
    ] == "medium"

    assert all(
        item["requires_human_review"]
        for item in result["recommendations"]
    )
