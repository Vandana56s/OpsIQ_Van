
import pandas as pd
import pytest

from backend.services.cancellation_service import (
    prepare_regional_comparison,
    decompose_cancellation_rate,
    validate_cancellation_reconciliation,
    summarize_cancellation_drivers,
    analyze_cancellations,
)


def make_data(orders, cancellations):

    return pd.DataFrame({
        "region": ["A", "B"],
        "total_orders": orders,
        "cancelled_orders": cancellations,
    })


def test_regional_weights():

    actual = make_data(
        [400, 600], [4, 30]
    )

    baseline = make_data(
        [800, 200], [8, 10]
    )

    result = prepare_regional_comparison(
        actual, baseline
    )

    assert result[
        "weight_actual"
    ].sum() == pytest.approx(1)

    assert result[
        "weight_baseline"
    ].sum() == pytest.approx(1)


def test_pure_mix_effect():

    actual = make_data(
        [400, 600], [4, 30]
    )

    baseline = make_data(
        [800, 200], [8, 10]
    )

    comparison = prepare_regional_comparison(
        actual, baseline
    )

    result = decompose_cancellation_rate(
        comparison
    )

    assert result[
        "rate_effect_pp"
    ].sum() == pytest.approx(0)

    assert result[
        "mix_effect_pp"
    ].sum() == pytest.approx(1.6)


def test_pure_rate_effect():

    baseline = make_data(
        [500, 500], [5, 10]
    )

    actual = make_data(
        [500, 500], [10, 20]
    )

    result = decompose_cancellation_rate(
        prepare_regional_comparison(
            actual, baseline
        )
    )

    assert result[
        "mix_effect_pp"
    ].sum() == pytest.approx(0)

    assert result[
        "rate_effect_pp"
    ].sum() == pytest.approx(1.5)


def test_no_change():

    data = make_data(
        [500, 500], [5, 10]
    )

    result = decompose_cancellation_rate(
        prepare_regional_comparison(
            data, data
        )
    )

    assert result[
        "total_contribution_pp"
    ].sum() == pytest.approx(0)


def test_low_sample_flag():

    actual = make_data(
        [2, 500], [1, 25]
    )

    baseline = make_data(
        [100, 500], [1, 25]
    )

    result = prepare_regional_comparison(
        actual, baseline
    ).set_index("region")

    assert bool(
        result.loc["A", "low_sample_size"]
    )

    assert not bool(
        result.loc["B", "low_sample_size"]
    )


def test_new_region():

    actual = make_data(
        [100, 100], [5, 10]
    )

    baseline = make_data(
        [100, 0], [5, 0]
    )

    result = decompose_cancellation_rate(
        prepare_regional_comparison(
            actual, baseline
        )
    ).set_index("region")

    assert pd.isna(
        result.loc["B", "rate_baseline"]
    )

    assert result.loc[
        "B", "rate_effect_pp"
    ] == pytest.approx(0)

    assert result[
        "total_contribution_pp"
    ].sum() == pytest.approx(2.5)


def test_zero_total_orders():

    actual = make_data(
        [0, 0], [0, 0]
    )

    baseline = make_data(
        [100, 100], [1, 2]
    )

    with pytest.raises(ValueError):

        prepare_regional_comparison(
            actual, baseline
        )


def test_reconciliation():

    actual = make_data(
        [400, 600], [4, 30]
    )

    baseline = make_data(
        [800, 200], [8, 10]
    )

    contributions = decompose_cancellation_rate(
        prepare_regional_comparison(
            actual, baseline
        )
    )

    result = (
        validate_cancellation_reconciliation(
            contributions,
            actual_rate=3.4,
            baseline_rate=1.8
        )
    )

    assert result["passed"]

    assert result[
        "reconciliation_error"
    ] == pytest.approx(0)


def test_failed_reconciliation():

    data = make_data(
        [100, 100], [1, 2]
    )

    contributions = decompose_cancellation_rate(
        prepare_regional_comparison(
            data, data
        )
    )

    with pytest.raises(ValueError):

        validate_cancellation_reconciliation(
            contributions,
            actual_rate=10,
            baseline_rate=1
        )


def test_driver_summary():

    actual = make_data(
        [400, 600], [4, 30]
    )

    baseline = make_data(
        [800, 200], [8, 10]
    )

    contributions = decompose_cancellation_rate(
        prepare_regional_comparison(
            actual, baseline
        )
    )

    result = summarize_cancellation_drivers(
        contributions,
        top_n=1
    )

    assert result[
        "top_increasing_drivers"
    ][0]["region"] == "B"

    assert result[
        "top_decreasing_drivers"
    ][0]["region"] == "A"


def test_real_cancellation_analysis():

    result = analyze_cancellations(
        "2018-07-12"
    )

    assert result["status"] == "success"

    assert result["decomposition"]["passed"]

    assert result["decomposition"][
        "reconciliation_error"
    ] == pytest.approx(
        0, abs=1e-8
    )

    assert result[
        "actual_cancelled_orders"
    ] > 0
