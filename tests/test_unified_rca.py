
import json

import pytest

from backend.services.unified_rca import (
    run_unified_rca,
    get_rca_tool_response,
)

from backend.services.rca_service import (
    analyze_business_date,
)

from backend.services.segment_analysis import (
    analyze_business_segments,
)

from backend.services.cancellation_service import (
    analyze_cancellations,
)


@pytest.fixture(scope="module")
def black_friday():

    return run_unified_rca(
        "2017-11-24"
    )


@pytest.fixture(scope="module")
def cancellation_case():

    return run_unified_rca(
        "2018-07-12"
    )


def test_successful_analysis(black_friday):

    assert black_friday["status"] == "success"

    assert black_friday["historical_demo"]


def test_schema_version(black_friday):

    assert black_friday["schema_version"] == "1.0"


def test_business_summary(black_friday):

    summary = black_friday["business_summary"]

    assert summary[
        "total_orders"
    ]["actual"] == 1176

    assert summary[
        "gmv"
    ]["actual"] == pytest.approx(
        149916.58
    )


def test_reconciliation(black_friday):

    assert black_friday["reliability"][
        "all_reconciliation_checks_passed"
    ]


def test_event_context(black_friday):

    events = black_friday[
        "event_context"
    ]["events"]

    assert any(
        event["event"] == "Black Friday"
        for event in events
    )


def test_recommendation_count(black_friday):

    assert black_friday[
        "recommendation_count"
    ] == 4


def test_cancellation_case(cancellation_case):

    summary = cancellation_case[
        "business_summary"
    ]

    assert summary[
        "cancellation_rate"
    ]["actual"] == pytest.approx(
        2.4193548387
    )


def test_small_sample_warning(cancellation_case):

    reliability = cancellation_case[
        "reliability"
    ]

    assert reliability[
        "low_sample_regions"
    ] == 25

    assert reliability[
        "low_sample_region_share_pct"
    ] == pytest.approx(100)


def test_no_causal_claim(black_friday):

    assert not black_friday[
        "reliability"
    ]["causal_relationship_confirmed"]


def test_execution_time(black_friday):

    assert black_friday[
        "execution_time_ms"
    ] >= 0


def test_json_serialization(black_friday):

    serialized = json.dumps(
        black_friday,
        allow_nan=False
    )

    assert isinstance(serialized, str)


def test_without_details():

    result = run_unified_rca(
        "2017-11-24",
        include_details=False
    )

    assert "detailed_analysis" not in result

    assert "business_summary" in result


def test_agent_tool_response():

    result = get_rca_tool_response(
        "2017-11-24"
    )

    assert result["status"] == "success"

    assert "segment_drivers" in result

    assert "gmv_decomposition" in result

    assert "detailed_analysis" not in result

    assert result["recommendation_count"] <= 5


def test_invalid_top_drivers():

    with pytest.raises(ValueError):

        run_unified_rca(
            "2017-11-24",
            top_drivers=0
        )


def test_invalid_recommendation_limit():

    with pytest.raises(ValueError):

        run_unified_rca(
            "2017-11-24",
            top_recommendations=0
        )


def test_reuse_rca_without_mutation():

    base = analyze_business_date(
        "2017-11-24"
    )

    original = json.dumps(
        base,
        sort_keys=True
    )

    analyze_business_segments(
        "2017-11-24",
        rca=base
    )

    assert json.dumps(
        base,
        sort_keys=True
    ) == original


def test_segment_date_mismatch():

    base = analyze_business_date(
        "2017-11-24"
    )

    with pytest.raises(ValueError):

        analyze_business_segments(
            "2017-11-25",
            rca=base
        )


def test_cancellation_date_mismatch():

    base = analyze_business_date(
        "2017-11-24"
    )

    with pytest.raises(ValueError):

        analyze_cancellations(
            "2017-11-25",
            rca=base
        )


def test_baseline_window_mismatch():

    base = analyze_business_date(
        "2017-11-24"
    )

    with pytest.raises(ValueError):

        analyze_business_segments(
            "2017-11-24",
            baseline_weeks=5,
            rca=base
        )
