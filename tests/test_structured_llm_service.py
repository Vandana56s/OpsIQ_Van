
import pytest

from pydantic import ValidationError

from backend.schemas.llm_schemas import (
    RoutingResponse,
    ContributorResponse,
    SQLResponse,
    MetricResponse,
    EvidenceSelectionResponse,
)

from backend.services.structured_llm_service import (
    generate_structured,
    classify_route,
    StructuredOutputError,
)


@pytest.mark.parametrize(
    "route",
    ["SQL", "FORECAST", "RCA", "RAG", "UNKNOWN"]
)
def test_valid_routes(route):

    response = RoutingResponse.model_validate_json(
        f'{{"route": "{route}"}}'
    )

    assert response.model_dump(
        mode="json"
    )["route"] == route


def test_invalid_route():

    with pytest.raises(ValidationError):

        RoutingResponse.model_validate_json(
            '{"route": "PREDICT"}'
        )


def test_missing_route():

    with pytest.raises(ValidationError):

        RoutingResponse.model_validate_json(
            '{}'
        )


def test_extra_field():

    with pytest.raises(ValidationError):

        RoutingResponse.model_validate_json(
            '{"route": "SQL", "extra": true}'
        )


def test_invalid_json():

    with pytest.raises(ValidationError):

        RoutingResponse.model_validate_json(
            "SQL"
        )


def test_valid_contributor():

    response = (
        ContributorResponse.model_validate_json(
            '{"contributor": "delivered_order_volume"}'
        )
    )

    assert response.model_dump(
        mode="json"
    )["contributor"] == "delivered_order_volume"


def test_invalid_contributor():

    with pytest.raises(ValidationError):

        ContributorResponse.model_validate_json(
            '{"contributor": "marketing"}'
        )


def test_empty_sql():

    with pytest.raises(ValidationError):

        SQLResponse.model_validate_json(
            '{"sql": ""}'
        )


def test_valid_metric_direction():

    response = MetricResponse.model_validate_json(
        '{"metric": "gmv", "direction": "decrease"}'
    )

    assert response.model_dump(
        mode="json"
    )["direction"] == "decrease"


def test_invalid_metric_direction():

    with pytest.raises(ValidationError):

        MetricResponse.model_validate_json(
            '{"metric": "gmv", "direction": "down"}'
        )


def test_evidence_boolean_type():

    with pytest.raises(ValidationError):

        EvidenceSelectionResponse.model_validate_json(
            '{"evidence_ids": [], '
            '"insufficient_evidence": "true"}'
        )


def test_evidence_list_limit():

    with pytest.raises(ValidationError):

        EvidenceSelectionResponse(
            evidence_ids=["E001"] * 11,
            insufficient_evidence=False
        )


class MockStructuredClient:

    model = "test-model"

    def __init__(
        self,
        content='{"route": "SQL"}',
        done_reason="stop"
    ):

        self.content = content

        self.done_reason = done_reason

        self.last_request = None

    def generate(self, **kwargs):

        self.last_request = kwargs

        return {
            "model": self.model,

            "content": self.content,

            "done_reason": self.done_reason,

            "metrics": {
                "execution_time_ms": 100,
                "tokens_per_second": 25
            }
        }


def test_structured_generation():

    client = MockStructuredClient()

    result = classify_route(
        "Count orders",
        client=client
    )

    assert result["status"] == "success"

    assert result["data"]["route"] == "SQL"

    assert result["schema_name"] == (
        "RoutingResponse"
    )


def test_schema_sent_to_client():

    client = MockStructuredClient()

    classify_route(
        "Count orders",
        client=client
    )

    schema = client.last_request[
        "response_format"
    ]

    assert schema == (
        RoutingResponse.model_json_schema()
    )


def test_invalid_structured_response():

    client = MockStructuredClient(
        content='{"route": "INVALID"}'
    )

    with pytest.raises(StructuredOutputError):

        classify_route(
            "Count orders",
            client=client
        )


def test_truncated_structured_response():

    client = MockStructuredClient(
        done_reason="length"
    )

    with pytest.raises(StructuredOutputError):

        classify_route(
            "Count orders",
            client=client
        )


def test_invalid_response_model():

    with pytest.raises(TypeError):

        generate_structured(
            prompt="Count orders",
            task="router",
            response_model=dict
        )


def test_prompt_metadata_preserved():

    client = MockStructuredClient()

    result = classify_route(
        "Count orders",
        client=client
    )

    assert result[
        "prompt_metadata"
    ]["task"] == "router"


def test_json_output_contract():

    client = MockStructuredClient()

    classify_route(
        "Count orders",
        client=client
    )

    assert "OUTPUT CONTRACT" in (
        client.last_request["system_prompt"]
    )
