
import json

import httpx
import pytest

from backend.services.llm_service import (
    OllamaClient,
    LLMServiceError,
    LLMConnectionError,
    LLMResponseError,
)


def create_mock_client(handler):

    return OllamaClient(
        transport=httpx.MockTransport(handler)
    )


def successful_response():

    return {
        "model": "qwen2.5:3b",

        "message": {
            "role": "assistant",
            "content": "Business analytics response."
        },

        "done": True,
        "done_reason": "stop",

        "prompt_eval_count": 40,
        "eval_count": 20,

        "eval_duration": 2_000_000_000,

        "load_duration": 500_000_000,
    }


def test_healthy_server():

    def handler(request):

        assert request.url.path == "/api/tags"

        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "qwen2.5:3b"}
                ]
            }
        )

    client = create_mock_client(handler)

    result = client.health_check()

    assert result["status"] == "healthy"
    assert result["model_available"]


def test_missing_model():

    def handler(request):

        return httpx.Response(
            200,
            json={"models": []}
        )

    client = create_mock_client(handler)

    result = client.health_check()

    assert result["status"] == "model_missing"


def test_successful_generation():

    def handler(request):

        assert request.url.path == "/api/chat"

        return httpx.Response(
            200,
            json=successful_response()
        )

    client = create_mock_client(handler)

    result = client.generate("Explain GMV.")

    assert result["status"] == "success"

    assert result["content"] == (
        "Business analytics response."
    )


def test_token_metrics():

    def handler(request):

        return httpx.Response(
            200,
            json=successful_response()
        )

    client = create_mock_client(handler)

    result = client.generate("Explain GMV.")

    metrics = result["metrics"]

    assert metrics["prompt_tokens"] == 40

    assert metrics["completion_tokens"] == 20

    assert metrics["total_tokens"] == 60

    assert metrics["tokens_per_second"] == 10

    assert metrics["load_duration_ms"] == 500


def test_request_payload():

    def handler(request):

        payload = json.loads(request.content)

        assert payload["model"] == "qwen2.5:3b"

        assert payload["stream"] is False

        assert payload["options"]["num_ctx"] == 4096

        assert payload["options"]["num_predict"] == 100

        assert payload["messages"][0]["role"] == "system"

        assert payload["messages"][1]["content"] == "Hello"

        return httpx.Response(
            200,
            json=successful_response()
        )

    client = create_mock_client(handler)

    client.generate(
        "Hello",
        max_tokens=100
    )


def test_structured_output_payload():

    def handler(request):

        payload = json.loads(request.content)

        assert payload["format"] == "json"

        return httpx.Response(
            200,
            json=successful_response()
        )

    client = create_mock_client(handler)

    client.generate(
        "Return JSON.",
        response_format="json"
    )


def test_empty_messages():

    client = OllamaClient()

    with pytest.raises(ValueError):

        client.chat([])


def test_invalid_role():

    client = OllamaClient()

    with pytest.raises(ValueError):

        client.chat([
            {
                "role": "invalid",
                "content": "Hello"
            }
        ])


def test_empty_prompt():

    client = OllamaClient()

    with pytest.raises(ValueError):

        client.generate("   ")


def test_invalid_temperature():

    client = OllamaClient()

    with pytest.raises(ValueError):

        client.generate(
            "Hello",
            temperature=-1
        )


def test_invalid_max_tokens():

    client = OllamaClient()

    with pytest.raises(ValueError):

        client.generate(
            "Hello",
            max_tokens=0
        )


def test_connection_failure():

    def handler(request):

        raise httpx.ConnectError(
            "Connection refused",
            request=request
        )

    client = create_mock_client(handler)

    with pytest.raises(LLMConnectionError):

        client.health_check()


def test_timeout():

    def handler(request):

        raise httpx.ReadTimeout(
            "Timed out",
            request=request
        )

    client = create_mock_client(handler)

    with pytest.raises(LLMServiceError):

        client.generate("Hello")


def test_http_error():

    def handler(request):

        return httpx.Response(
            500,
            json={"error": "Internal error"}
        )

    client = create_mock_client(handler)

    with pytest.raises(LLMResponseError):

        client.generate("Hello")


def test_invalid_json():

    def handler(request):

        return httpx.Response(
            200,
            text="Invalid JSON"
        )

    client = create_mock_client(handler)

    with pytest.raises(LLMResponseError):

        client.generate("Hello")


def test_missing_message():

    def handler(request):

        return httpx.Response(
            200,
            json={"done": True}
        )

    client = create_mock_client(handler)

    with pytest.raises(LLMResponseError):

        client.generate("Hello")


def test_empty_response():

    def handler(request):

        data = successful_response()

        data["message"]["content"] = ""

        return httpx.Response(
            200,
            json=data
        )

    client = create_mock_client(handler)

    with pytest.raises(LLMResponseError):

        client.generate("Hello")


def test_incomplete_response():

    def handler(request):

        data = successful_response()

        data["done"] = False

        return httpx.Response(
            200,
            json=data
        )

    client = create_mock_client(handler)

    with pytest.raises(LLMResponseError):

        client.generate("Hello")
