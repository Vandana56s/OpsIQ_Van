
import pandas as pd
import pytest

from backend.services.segment_analysis import (
    fetch_segment_gmv,
    aggregate_segments,
    calculate_segment_contributions,
    validate_reconciliation,
    summarize_contributions,
    analyze_business_segments,
)


@pytest.fixture
def segment_data():

    actual = pd.DataFrame({
        "segment": ["A", "B", "C"],
        "gmv": [200.0, 50.0, 100.0],
        "item_count": [2, 1, 1],
        "delivered_orders": [2, 1, 1],
    })

    baseline = pd.DataFrame({
        "segment": ["A", "B", "D"],
        "gmv": [100.0, 100.0, 50.0],
        "item_count": [1, 2, 1],
        "delivered_orders": [1, 2, 1],
    })

    return actual, baseline


def test_invalid_dimension():

    with pytest.raises(ValueError):

        fetch_segment_gmv(
            None,
            ["2017-11-24"],
            "invalid_dimension"
        )


def test_baseline_zero_activity_days():

    df = pd.DataFrame({
        "segment": ["A", "A"],
        "gmv": [1000, 2000],
        "item_count": [10, 20],
        "delivered_orders": [10, 20],
    })

    result = aggregate_segments(
        df,
        number_of_days=4
    )

    assert result.loc[0, "gmv"] == 750


def test_invalid_number_of_days():

    with pytest.raises(ValueError):

        aggregate_segments(
            pd.DataFrame(),
            number_of_days=0
        )


def test_outer_join(segment_data):

    actual, baseline = segment_data

    result = calculate_segment_contributions(
        actual,
        baseline
    )

    assert set(result["segment"]) == {
        "A", "B", "C", "D"
    }


def test_newly_active_segment(segment_data):

    result = calculate_segment_contributions(
        *segment_data
    ).set_index("segment")

    assert result.loc[
        "C", "segment_status"
    ] == "newly_active"

    assert result.loc[
        "C", "gmv_change"
    ] == 100


def test_inactive_segment(segment_data):

    result = calculate_segment_contributions(
        *segment_data
    ).set_index("segment")

    assert result.loc[
        "D", "segment_status"
    ] == "inactive"

    assert result.loc[
        "D", "gmv_change"
    ] == -50


def test_zero_baseline_percentage(segment_data):

    result = calculate_segment_contributions(
        *segment_data
    ).set_index("segment")

    assert pd.isna(
        result.loc["C", "gmv_change_pct"]
    )


def test_contribution_reconciliation(segment_data):

    result = calculate_segment_contributions(
        *segment_data
    )

    reconciliation = validate_reconciliation(
        result,
        actual_gmv=350,
        baseline_gmv=250
    )

    assert reconciliation["passed"]

    assert reconciliation[
        "segment_gmv_change"
    ] == 100


def test_failed_reconciliation(segment_data):

    result = calculate_segment_contributions(
        *segment_data
    )

    with pytest.raises(ValueError):

        validate_reconciliation(
            result,
            actual_gmv=500,
            baseline_gmv=250
        )


def test_contribution_share(segment_data):

    result = calculate_segment_contributions(
        *segment_data
    )

    assert result[
        "contribution_share_pct"
    ].sum() == pytest.approx(100)


def test_positive_negative_drivers(segment_data):

    result = calculate_segment_contributions(
        *segment_data
    )

    summary = summarize_contributions(
        result
    )

    assert summary["positive_segments"] == 2

    assert summary["negative_segments"] == 2

    assert summary["net_gmv_change"] == 100


def test_top_n_limit(segment_data):

    result = calculate_segment_contributions(
        *segment_data
    )

    summary = summarize_contributions(
        result,
        top_n=1
    )

    assert len(
        summary["top_positive_drivers"]
    ) == 1

    assert len(
        summary["top_negative_drivers"]
    ) == 1


def test_real_database_segments():

    result = analyze_business_segments(
        "2017-11-24"
    )

    assert set(result["segment_analysis"]) == {
        "category",
        "region",
        "seller"
    }

    for data in result[
        "segment_analysis"
    ].values():

        assert data[
            "reconciliation"
        ]["passed"]

        assert data["summary"][
            "net_gmv_change"
        ] == pytest.approx(
            127250.71,
            abs=0.01
        )
