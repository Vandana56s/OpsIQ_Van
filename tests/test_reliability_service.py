
import json
import pytest

from backend.services.reliability_service import (
    classify_business_intent,
    validate_semantic_selection,
    deterministic_fallback,
    select_evidence_reliably,
)

from backend.services.evidence_service import (
    EvidenceValidationError,
)

from backend.services.llm_service import (
    LLMConnectionError,
)


@pytest.fixture
def catalog():

    return [
        {
            "evidence_id": "E001",
            "category": "total_orders",
            "statement": "Orders declined by 40%."
        },
        {
            "evidence_id": "E002",
            "category": "gmv",
            "statement": "GMV declined by 30%."
        },
        {
            "evidence_id": "E005",
            "category": "gmv_driver",
            "statement": (
                "Delivered order volume was "
                "the dominant contributor."
            )
        }
    ]


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Why did GMV decline?", "gmv_drivers"),
        ("What was the GMV change?", "gmv"),
        ("What actions should we take?", "recommendations"),
        ("What was the cancellation rate?", "cancellations"),
        ("How did AOV change?", "aov"),
        ("How did orders change?", "orders"),
        ("What was competitor spending?", "unsupported")
    ]
)
def test_business_intent(
    question,
    expected
):

    assert classify_business_intent(
        question
    ) == expected


def test_valid_semantic_selection(catalog):

    assert validate_semantic_selection(
        "Why did GMV decline?",
        catalog,
        catalog,
        False
    )


def test_missing_driver(catalog):

    with pytest.raises(EvidenceValidationError):

        validate_semantic_selection(
            "Why did GMV decline?",
            [catalog[1]],
            catalog,
            False
        )


def test_fallback(catalog):

    result = deterministic_fallback(
        "Why did GMV decline?",
        catalog
    )

    assert result["selection_method"] == (
        "deterministic_fallback"
    )

    assert len(
        result["selected_evidence"]
    ) == 3


def test_unsupported_fallback(catalog):

    result = deterministic_fallback(
        "What was the competitor budget?",
        catalog
    )

    assert result["insufficient_evidence"] is True

    assert result["selected_evidence"] == []


class MockRetryClient:

    model = "test-model"

    def __init__(self, responses):

        self.responses = list(responses)

        self.calls = []

    def generate(self, **kwargs):

        self.calls.append(kwargs)

        response = self.responses.pop(0)

        if isinstance(response, Exception):

            raise response

        return {
            "model": self.model,

            "content": json.dumps(response),

            "done_reason": "stop",

            "metrics": {
                "execution_time_ms": 100
            }
        }


VALID_RESPONSE = {
    "evidence_ids": [
        "E001",
        "E002",
        "E005"
    ],

    "insufficient_evidence": False
}


INVALID_RESPONSE = {
    "evidence_ids": ["E999"],

    "insufficient_evidence": False
}


def test_first_attempt_success(catalog):

    client = MockRetryClient(
        [VALID_RESPONSE]
    )

    result = select_evidence_reliably(
        "Why did GMV decline?",
        catalog,
        client
    )

    assert result["attempt_count"] == 1

    assert result["fallback_used"] is False


def test_retry_success(catalog):

    client = MockRetryClient([
        INVALID_RESPONSE,
        VALID_RESPONSE
    ])

    result = select_evidence_reliably(
        "Why did GMV decline?",
        catalog,
        client
    )

    assert result["attempt_count"] == 2

    assert result["fallback_used"] is False

    assert "validation_feedback" in (
        client.calls[1]["prompt"]
    )


def test_retry_exhausted(catalog):

    client = MockRetryClient([
        INVALID_RESPONSE,
        INVALID_RESPONSE
    ])

    result = select_evidence_reliably(
        "Why did GMV decline?",
        catalog,
        client
    )

    assert result["attempt_count"] == 2

    assert result["fallback_used"] is True


def test_connection_failure(catalog):

    client = MockRetryClient([
        LLMConnectionError(
            "Server unavailable"
        )
    ])

    result = select_evidence_reliably(
        "Why did GMV decline?",
        catalog,
        client
    )

    assert result["attempt_count"] == 1

    assert result["fallback_used"] is True


def test_unsupported_question_skips_llm(
    catalog
):

    client = MockRetryClient([])

    result = select_evidence_reliably(
        "What was the competitor budget?",
        catalog,
        client
    )

    assert result["attempt_count"] == 0

    assert result["insufficient_evidence"] is True

    assert len(client.calls) == 0


def test_semantic_retry(catalog):

    client = MockRetryClient([
        {
            "evidence_ids": ["E002"],
            "insufficient_evidence": False
        },
        VALID_RESPONSE
    ])

    result = select_evidence_reliably(
        "Why did GMV decline?",
        catalog,
        client
    )

    assert result["attempt_count"] == 2

    assert result["fallback_used"] is False


def test_retry_output_budget(catalog):

    client = MockRetryClient([
        INVALID_RESPONSE,
        VALID_RESPONSE
    ])

    select_evidence_reliably(
        "Why did GMV decline?",
        catalog,
        client
    )

    assert client.calls[0]["max_tokens"] == 256

    assert client.calls[1]["max_tokens"] == 512
