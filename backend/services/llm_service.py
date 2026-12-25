import json
import time

import httpx

from config.llm_config import (
    OLLAMA_BASE_URL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_CONTEXT_LENGTH,
    LLM_MAX_TOKENS,
    LLM_TIMEOUT_SECONDS,
    LLM_CONNECT_TIMEOUT,
    LLM_KEEP_ALIVE,
    LLM_SEED,
    DEFAULT_SYSTEM_PROMPT,
)


class LLMServiceError(RuntimeError):
    """Base exception for LLM service failures."""


class LLMConnectionError(LLMServiceError):
    """Ollama server is unreachable."""


class LLMResponseError(LLMServiceError):
    """Invalid or unsuccessful LLM response."""

class OllamaClient:

    def __init__(
        self,
        base_url=OLLAMA_BASE_URL,
        model=LLM_MODEL,
        transport=None
    ):

        self.base_url = base_url.rstrip("/")
        self.model = model

        self.timeout = httpx.Timeout(
            LLM_TIMEOUT_SECONDS,
            connect=LLM_CONNECT_TIMEOUT
        )

        self.transport = transport


    def _request(self, method, endpoint, **kwargs):

        url = f"{self.base_url}{endpoint}"

        try:

            with httpx.Client(
                timeout=self.timeout,
                transport=self.transport,
                trust_env=False
            ) as client:

                response = client.request(
                    method,
                    url,
                    **kwargs
                )

                response.raise_for_status()

                data = response.json()

        except httpx.ConnectError as exc:

            raise LLMConnectionError(
                "Cannot connect to Ollama. "
                "Ensure the Ollama server is running."
            ) from exc

        except httpx.TimeoutException as exc:

            raise LLMServiceError(
                "Ollama request timed out."
            ) from exc

        except httpx.HTTPStatusError as exc:

            raise LLMResponseError(
                f"Ollama returned HTTP "
                f"{exc.response.status_code}: "
                f"{exc.response.text[:300]}"
            ) from exc

        except httpx.RequestError as exc:

            raise LLMServiceError(
                "Ollama request failed."
            ) from exc

        except ValueError as exc:

            raise LLMResponseError(
                "Ollama returned invalid JSON."
            ) from exc

        if not isinstance(data, dict):

            raise LLMResponseError(
                "Expected a JSON object."
            )

        if data.get("error"):

            raise LLMResponseError(
                str(data["error"])
            )

        return data
    def list_models(self):

        data = self._request(
            "GET",
            "/api/tags"
        )

        models = data.get("models")

        if not isinstance(models, list):

            raise LLMResponseError(
                "Invalid model list response."
            )

        return models


    def health_check(self):

        models = self.list_models()

        available_models = [
            model["name"]
            for model in models
            if isinstance(model, dict)
            and "name" in model
        ]

        model_available = (
            self.model in available_models
        )

        return {
            "status": (
                "healthy"
                if model_available
                else "model_missing"
            ),

            "server_available": True,

            "configured_model": self.model,

            "model_available": model_available,

            "available_models": available_models,
        }
    @staticmethod
    def validate_messages(messages):

        if not isinstance(messages, list):

            raise ValueError(
                "Messages must be a list."
            )

        if not messages:

            raise ValueError(
                "Messages cannot be empty."
            )

        allowed_roles = {
            "system",
            "user",
            "assistant"
        }

        for message in messages:

            if not isinstance(message, dict):

                raise ValueError(
                    "Each message must be a dictionary."
                )

            if message.get("role") not in allowed_roles:

                raise ValueError(
                    "Invalid message role."
                )

            content = message.get("content")

            if (
                not isinstance(content, str)
                or not content.strip()
            ):

                raise ValueError(
                    "Message content cannot be empty."
                )
    
    def chat(
        self,
        messages,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        response_format=None
    ):

        self.validate_messages(messages)

        if not 0 <= temperature <= 2:

            raise ValueError(
                "Temperature must be between 0 and 2."
            )

        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens <= 0
            or max_tokens >= LLM_CONTEXT_LENGTH
        ):

            raise ValueError(
                "Invalid max_tokens value."
            )

        payload = {
            "model": self.model,

            "messages": messages,

            "stream": False,

            "keep_alive": LLM_KEEP_ALIVE,

            "options": {
                "temperature": temperature,

                "num_ctx": LLM_CONTEXT_LENGTH,

                "num_predict": max_tokens,

                "seed": LLM_SEED,
            },
        }

        if response_format is not None:

            payload["format"] = response_format

        start_time = time.perf_counter()

        data = self._request(
            "POST",
            "/api/chat",
            json=payload
        )

        execution_time = (
            time.perf_counter() - start_time
        )

        message = data.get("message")

        if not isinstance(message, dict):

            raise LLMResponseError(
                "Response does not contain a message."
            )

        content = message.get("content")

        if (
            not isinstance(content, str)
            or not content.strip()
        ):

            raise LLMResponseError(
                "Model returned an empty response."
            )

        if data.get("done") is not True:

            raise LLMResponseError(
                "Model response is incomplete."
            )

        prompt_tokens = data.get(
            "prompt_eval_count", 0
        ) or 0

        completion_tokens = data.get(
            "eval_count", 0
        ) or 0

        generation_duration = (
            data.get("eval_duration", 0) or 0
        ) / 1_000_000_000

        tokens_per_second = (
            completion_tokens / generation_duration
            if generation_duration > 0
            else None
        )

        return {
            "status": "success",

            "model": data.get(
                "model", self.model
            ),

            "content": content.strip(),

            "done_reason": data.get(
                "done_reason"
            ),

            "metrics": {
                "execution_time_ms": round(
                    execution_time * 1000, 2
                ),

                "prompt_tokens": prompt_tokens,

                "completion_tokens": completion_tokens,

                "total_tokens": (
                    prompt_tokens + completion_tokens
                ),

                "tokens_per_second": (
                    round(tokens_per_second, 2)
                    if tokens_per_second is not None
                    else None
                ),

                "load_duration_ms": round(
                    (data.get("load_duration", 0) or 0)
                    / 1_000_000,
                    2
                ),
            },
        }

    def generate(
        self,
        prompt,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        response_format=None
    ):

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        return self.chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format
        )

if __name__ == "__main__":

    client = OllamaClient()

    print("\nOLLAMA HEALTH CHECK")

    health = client.health_check()

    print(json.dumps(health, indent=4))

    if not health["model_available"]:

        raise SystemExit(
            "Configured model is not installed."
        )

    prompt = """
    A business experienced:

    - Order volume decline: 43.89%
    - GMV decline: 31.48%
    - Average order value increase: 28.11%

    Explain these observations in three sentences.

    Use only the supplied evidence.
    Do not invent causes.
    """

    print("\nGENERATING BUSINESS RESPONSE...")

    result = client.generate(
        prompt=prompt,
        max_tokens=256
    )

    print("\nMODEL RESPONSE")

    print(result["content"])

    print("\nINFERENCE METRICS")

    print(json.dumps(
        result["metrics"],
        indent=4
    ))

    print("\nDONE REASON:", result["done_reason"])