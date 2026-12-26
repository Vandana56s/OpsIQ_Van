from pydantic import (
    BaseModel,
    ValidationError,
)

from backend.services.llm_service import (
    OllamaClient,
    LLMServiceError,
)

from backend.services.prompt_service import (
    get_system_prompt,
    get_prompt_metadata,
)

from backend.schemas.llm_schemas import (
    RoutingResponse,
    ContributorResponse,
    SQLResponse,
    MetricResponse,
)


class StructuredOutputError(LLMServiceError):

    pass


def generate_structured(
    prompt,
    task,
    response_model,
    client=None,
    temperature=0.1,
    max_tokens=256
):

    if (
        not isinstance(response_model, type)
        or not issubclass(response_model, BaseModel)
    ):

        raise TypeError(
            "response_model must be a Pydantic model."
        )

    if client is None:

        client = OllamaClient()

    schema = response_model.model_json_schema()

    system_prompt = get_system_prompt(task)

    system_prompt += (
        "\n\nOUTPUT CONTRACT:\n"
        "Return exactly one JSON object "
        "matching the supplied JSON schema. "
        "This JSON output requirement overrides "
        "any plain-text formatting examples. "
        "Do not include markdown or additional text."
    )

    result = client.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=schema
    )

    if result["done_reason"] == "length":

        raise StructuredOutputError(
            "Structured response was truncated."
        )

    try:

        validated = response_model.model_validate_json(
            result["content"]
        )

    except ValidationError as exc:

        raise StructuredOutputError(
            f"Structured output validation failed: {exc}"
        ) from exc

    return {
        "status": "success",

        "model": result["model"],

        "data": validated.model_dump(
            mode="json"
        ),

        "raw_response": result["content"],

        "schema_name": response_model.__name__,

        "prompt_metadata": get_prompt_metadata(
            task
        ),

        "metrics": result["metrics"]
    }

def classify_route(question, client=None):

    return generate_structured(
        prompt=question,
        task="router",
        response_model=RoutingResponse,
        client=client,
        max_tokens=128
    )

def classify_gmv_contributor(
    evidence,
    client=None
):

    return generate_structured(
        prompt=evidence,
        task="business_interpretation",
        response_model=ContributorResponse,
        client=client,
        max_tokens=128
    )

def generate_structured_sql(
    question,
    client=None
):

    return generate_structured(
        prompt=question,
        task="sql_generation",
        response_model=SQLResponse,
        client=client,
        max_tokens=256
    )

def classify_metric_direction(
    evidence,
    client=None
):

    return generate_structured(
        prompt=evidence,
        task="business_interpretation",
        response_model=MetricResponse,
        client=client,
        max_tokens=128
    )