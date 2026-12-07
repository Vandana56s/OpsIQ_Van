
import pandas as pd
import pytest

from backend.services.rca_service import (
    get_baseline_dates,
    calculate_period_metrics,
    compare_metric,
    decompose_gmv,
    analyze_business_date,
)


def test_baseline_date_count():

    dates = get_baseline_dates(
        "2017-11-24"
    )

    assert len(dates) == 4


def test_baseline_same_weekday():

    dates = get_baseline_dates(
        "2017-11-24"
    )

    assert all(
        day.day_of_week == 4
        for day in dates
    )


def test_baseline_no_future_data():

    target = pd.Timestamp(
        "2017-11-24"
    )

    dates = get_baseline_dates(target)

    assert all(
        day < target
        for day in dates
    )


def test_invalid_baseline_window():

    with pytest.raises(ValueError):

        get_baseline_dates(
            "2017-11-24",
            weeks=0
        )


def test_weighted_average_order_value():

    df = pd.DataFrame({
        "total_orders": [100, 300],
        "delivered_orders": [100, 300],
        "cancelled_orders": [0, 0],
        "eligible_delivered_orders": [100, 300],
        "gmv": [10000, 60000],
    })

    result = calculate_period_metrics(df)

    assert result["average_order_value"] == 175

    assert result["gmv"] == 35000

    assert result["eligible_delivered_orders"] == 200


def test_percentage_change():

    result = compare_metric(
        actual=150,
        baseline=100
    )

    assert result["change_pct"] == 50

    assert result["direction"] == "increase"


def test_zero_baseline():

    result = compare_metric(
        actual=10,
        baseline=0
    )

    assert result["change_pct"] is None

    assert result["absolute_change"] == 10


def test_percentage_point_change():

    result = compare_metric(
        actual=2.0,
        baseline=0.5,
        is_rate=True
    )

    assert result["percentage_point_change"] == 1.5

    assert result["change_pct"] == 300


def test_gmv_decomposition():

    baseline = {
        "eligible_delivered_orders": 200,
        "average_order_value": 150,
        "gmv": 30000,
    }

    actual = {
        "eligible_delivered_orders": 160,
        "average_order_value": 120,
        "gmv": 19200,
    }

    result = decompose_gmv(
        actual,
        baseline
    )

    assert result["volume_effect"] == -5400

    assert result["aov_effect"] == -5400

    assert result["total_gmv_change"] == -10800

    assert result["reconciliation_error"] == 0


def test_offsetting_drivers():

    baseline = {
        "eligible_delivered_orders": 100,
        "average_order_value": 100,
        "gmv": 10000,
    }

    actual = {
        "eligible_delivered_orders": 200,
        "average_order_value": 50,
        "gmv": 10000,
    }

    result = decompose_gmv(
        actual,
        baseline
    )

    assert result["total_gmv_change"] == 0

    assert result["volume_effect"] > 0

    assert result["aov_effect"] < 0

    assert result["explained_change"] == 0


def test_invalid_gmv_reconciliation():

    baseline = {
        "eligible_delivered_orders": 100,
        "average_order_value": 100,
        "gmv": 10000,
    }

    actual = {
        "eligible_delivered_orders": 200,
        "average_order_value": 100,
        "gmv": 50000,
    }

    with pytest.raises(ValueError):

        decompose_gmv(actual, baseline)


def test_missing_aov():

    baseline = {
        "eligible_delivered_orders": 0,
        "average_order_value": None,
        "gmv": 0,
    }

    actual = {
        "eligible_delivered_orders": 100,
        "average_order_value": 100,
        "gmv": 10000,
    }

    result = decompose_gmv(
        actual,
        baseline
    )

    assert result["status"] == "unavailable"


def test_historical_date_restriction():

    with pytest.raises(ValueError):

        analyze_business_date(
            "2026-12-01"
        )


def test_real_database_analysis():

    result = analyze_business_date(
        "2017-11-24"
    )

    assert result["status"] == "success"

    assert result["actual_metrics"][
        "total_orders"
    ] == 1176

    assert result["gmv_decomposition"][
        "reconciliation_error"
    ] == pytest.approx(
        0,
        abs=1e-6
    )
