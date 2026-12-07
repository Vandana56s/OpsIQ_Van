
import numpy as np
import pandas as pd
import pytest

from ml.anomaly_evaluation import (
    inject_anomaly,
    select_evaluation_dates,
    calculate_detection_metrics,
    evaluate_predictions,
)

from config.anomaly_config import (
    SYNTHETIC_SCENARIOS,
)


@pytest.fixture
def sample_data():

    return pd.DataFrame({

        "demand_date": pd.date_range(

            "2018-01-01",

            periods=10
        ),

        "total_orders": 200.0,

        "gmv": 25000.0,

        "average_order_value": 125.0,

        "cancellation_rate": 0.5
    })


def test_demand_spike(sample_data):

    modified = inject_anomaly(

        sample_data,

        "2018-01-05",

        "demand_spike"
    )

    assert modified.loc[4, "total_orders"] == 400

    assert modified.loc[4, "gmv"] == 50000


def test_demand_drop(sample_data):

    modified = inject_anomaly(

        sample_data,

        "2018-01-05",

        "demand_drop"
    )

    assert modified.loc[4, "total_orders"] == 80


def test_original_data_unchanged(sample_data):

    original = sample_data.copy(deep=True)

    inject_anomaly(

        sample_data,

        "2018-01-05",

        "aov_spike"
    )

    pd.testing.assert_frame_equal(

        sample_data,

        original
    )


def test_only_target_date_modified(sample_data):

    modified = inject_anomaly(

        sample_data,

        "2018-01-05",

        "combined_deterioration"
    )

    pd.testing.assert_frame_equal(

        sample_data.drop(index=4),

        modified.drop(index=4)
    )


def test_cancellation_rate_bound(sample_data):

    sample_data.loc[4, "cancellation_rate"] = 99.0

    modified = inject_anomaly(

        sample_data,

        "2018-01-05",

        "cancellation_spike"
    )

    assert modified.loc[4, "cancellation_rate"] == 100


def test_invalid_scenario(sample_data):

    with pytest.raises(ValueError):

        inject_anomaly(

            sample_data,

            "2018-01-05",

            "unknown"
        )


def test_invalid_target_date(sample_data):

    with pytest.raises(ValueError):

        inject_anomaly(

            sample_data,

            "2020-01-01",

            "demand_spike"
        )


def test_perfect_detection():

    metrics = calculate_detection_metrics(

        [0, 0, 1, 1],

        [0, 0, 1, 1]
    )

    assert metrics["precision"] == 1

    assert metrics["recall"] == 1

    assert metrics["f1_score"] == 1


def test_confusion_matrix():

    metrics = calculate_detection_metrics(

        [0, 0, 1, 1],

        [0, 1, 0, 1]
    )

    assert metrics["true_positives"] == 1

    assert metrics["false_positives"] == 1

    assert metrics["false_negatives"] == 1

    assert metrics["true_negatives"] == 1

    assert metrics["f1_score"] == 0.5


def test_no_positive_predictions():

    metrics = calculate_detection_metrics(

        [0, 0, 1, 1],

        [0, 0, 0, 0]
    )

    assert metrics["precision"] == 0

    assert metrics["recall"] == 0


def test_reproducible_sampling():

    comparison = pd.DataFrame({

        "demand_date": pd.date_range(

            "2017-01-01",

            periods=100
        ),

        "detection_status": "neither"
    })

    first = select_evaluation_dates(
        comparison
    )

    second = select_evaluation_dates(
        comparison
    )

    pd.testing.assert_frame_equal(

        first,

        second
    )

    assert len(first) == 60

    assert first["demand_date"].is_unique


def test_scenario_coverage():

    comparison = pd.DataFrame({

        "demand_date": pd.date_range(

            "2017-01-01",

            periods=100
        ),

        "detection_status": "neither"
    })

    experiments = select_evaluation_dates(
        comparison
    )

    assert set(

        experiments["scenario"]

    ) == set(SYNTHETIC_SCENARIOS)

    assert (

        experiments["scenario"]

        .value_counts() == 10

    ).all()
