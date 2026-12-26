
import pytest

from evaluation.grounded_evaluation import (
    load_grounded_benchmark,
    calculate_evidence_coverage,
    verify_evidence_integrity,
    evaluate_grounded_response,
    percentage,
    UnavailableClient,
)

from backend.services.llm_service import (
    LLMConnectionError,
)


@pytest.fixture
def catalog():

    return [
        {
            "evidence_id": "E002",
            "category": "gmv",
            "statement": "GMV declined by 31.48%.",
            "source": "business_summary.gmv"
        },
        {
            "evidence_id": "E005",
            "category": "gmv_driver",
            "statement": "Volume was the dominant contributor.",
            "source": "business_summary.gmv_primary_driver"
        }
    ]


def test_benchmark_count():

    assert len(
        load_grounded_benchmark()
    ) == 12


def test_full_coverage(catalog):

    assert calculate_evidence_coverage(
        ["gmv", "gmv_driver"],
        catalog
    ) == 1.0


def test_partial_coverage(catalog):

    assert calculate_evidence_coverage(
        ["gmv", "gmv_driver"],
        [catalog[0]]
    ) == 0.5


def test_zero_coverage():

    assert calculate_evidence_coverage(
        ["gmv"],
        []
    ) == 0.0


def test_no_required_categories():

    assert calculate_evidence_coverage(
        [],
        []
    ) is None


def test_valid_integrity(catalog):

    assert verify_evidence_integrity(
        catalog,
        catalog
    )


def test_unknown_evidence(catalog):

    modified = dict(catalog[0])

    modified["evidence_id"] = "E999"

    assert not verify_evidence_integrity(
        [modified],
        catalog
    )


def test_modified_statement(catalog):

    modified = dict(catalog[0])

    modified["statement"] = "GMV declined by 90%."

    assert not verify_evidence_integrity(
        [modified],
        catalog
    )


def test_duplicate_evidence(catalog):

    assert not verify_evidence_integrity(
        [catalog[0], catalog[0]],
        catalog
    )


def test_percentage():

    assert percentage(3, 4) == 75.0


def test_zero_denominator():

    assert percentage(0, 0) is None


def test_unavailable_client():

    with pytest.raises(LLMConnectionError):

        UnavailableClient().generate()


def test_valid_grounded_response(catalog):

    case = {
        "required_categories": [
            "gmv",
            "gmv_driver"
        ],
        "expected_insufficient": False
    }

    result = {
        "selected_evidence": catalog,
        "insufficient_evidence": False,
        "historical_demo": True,
        "answer": "\n".join(
            f"{item['statement']} [{item['evidence_id']}]"
            for item in catalog
        )
    }

    evaluation = evaluate_grounded_response(
        case,
        result,
        catalog
    )

    assert evaluation["passed"] is True


def test_incomplete_grounded_response(catalog):

    case = {
        "required_categories": [
            "gmv",
            "gmv_driver"
        ],
        "expected_insufficient": False
    }

    result = {
        "selected_evidence": [catalog[0]],
        "insufficient_evidence": False,
        "historical_demo": True,
        "answer": "GMV declined by 31.48%. [E002]"
    }

    evaluation = evaluate_grounded_response(
        case,
        result,
        catalog
    )

    assert evaluation["passed"] is False

    assert evaluation["evidence_coverage"] == 0.5


def test_correct_abstention(catalog):

    case = {
        "required_categories": [],
        "expected_insufficient": True
    }

    result = {
        "selected_evidence": [],
        "insufficient_evidence": True,
        "historical_demo": True,
        "answer": "Insufficient evidence."
    }

    evaluation = evaluate_grounded_response(
        case,
        result,
        catalog
    )

    assert evaluation["passed"] is True
