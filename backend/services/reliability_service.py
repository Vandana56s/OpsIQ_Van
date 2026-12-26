
import json
import time
import re

from config.guardrail_config import (
    MAX_LLM_ATTEMPTS,
    INITIAL_OUTPUT_TOKENS,
    RETRY_OUTPUT_TOKENS,
)

from backend.services.llm_service import (
    OllamaClient,
    LLMServiceError,
    LLMConnectionError,
)

from backend.services.structured_llm_service import (
    generate_structured,
    StructuredOutputError,
)

from backend.services.prompt_service import (
    get_system_prompt,
)

from backend.services.evidence_service import (
    validate_evidence_selection,
    EvidenceValidationError,
)

from backend.services.context_service import (
    validate_context_budget,
    validate_question,
    validate_catalog_size,
    ContextBudgetError,
)

from backend.schemas.llm_schemas import (
    EvidenceSelectionResponse,
)


def classify_business_intent(question):

    text = question.lower()

    if re.search(
        r"\b(competitor|competitors|marketing budget|"
        r"advertising spend|website traffic)\b",
        text
    ):

        return "unsupported"

    if re.search(
        r"\b(action|actions|recommend|recommendation|"
        r"recommendations|next steps|should)\b",
        text
    ):

        return "recommendations"

    if re.search(
        r"\b(gmv|revenue|sales)\b",
        text
    ):

        if re.search(
            r"\b(why|reason|driver|drivers|cause|causes)\b",
            text
        ):

            return "gmv_drivers"

        return "gmv"

    if re.search(
        r"\b(cancellation|cancellations|cancelled|canceled)\b",
        text
    ):

        return "cancellations"

    if re.search(
        r"\b(aov|average order value)\b",
        text
    ):

        return "aov"

    if re.search(
        r"\b(orders|order volume|demand)\b",
        text
    ):

        return "orders"

    return "general"

REQUIRED_CATEGORIES = {
    "gmv_drivers": {
        "gmv",
        "gmv_driver"
    },

    "gmv": {"gmv"},

    "cancellations": {
        "cancellation_rate"
    },

    "aov": {
        "average_order_value"
    },

    "orders": {
        "total_orders"
    },

    "recommendations": {
        "recommendation"
    }
}


def validate_semantic_selection(
    question,
    selected_evidence,
    evidence_catalog,
    insufficient_evidence
):

    intent = classify_business_intent(
        question
    )

    selected_categories = {
        item["category"]
        for item in selected_evidence
    }

    available_categories = {
        item["category"]
        for item in evidence_catalog
    }

    if intent == "unsupported":

        if (
            not insufficient_evidence
            or selected_evidence
        ):

            raise EvidenceValidationError(
                "Unsupported question requires "
                "an insufficient-evidence response."
            )

        return True

    required = REQUIRED_CATEGORIES.get(
        intent,
        set()
    )

    available_required = (
        required & available_categories
    )

    missing = (
        available_required - selected_categories
    )

    if missing:

        raise EvidenceValidationError(
            "Missing required evidence categories: "
            + ", ".join(sorted(missing))
        )

    if required - available_categories:

        if not insufficient_evidence:

            raise EvidenceValidationError(
                "Required evidence is unavailable."
            )

    if not selected_evidence and not insufficient_evidence:

        raise EvidenceValidationError(
            "Empty evidence selection."
        )

    return True


def deterministic_fallback(
    question,
    evidence_catalog
):

    intent = classify_business_intent(
        question
    )

    fallback_categories = {
        "gmv_drivers": {
            "gmv",
            "gmv_driver",
            "total_orders",
            "average_order_value",
            "calendar_event"
        },

        "gmv": {
            "gmv"
        },

        "cancellations": {
            "cancellation_rate"
        },

        "aov": {
            "average_order_value"
        },

        "orders": {
            "total_orders"
        },

        "recommendations": {
            "recommendation"
        }
    }

    if intent in {
        "unsupported",
        "general"
    }:

        return {
            "selected_evidence": [],
            "insufficient_evidence": True,
            "model": None,
            "metrics": None,
            "prompt_metadata": None,
            "selection_method": (
                "deterministic_fallback"
            )
        }

    categories = fallback_categories.get(
        intent,
        set()
    )

    selected = [
        item for item in evidence_catalog
        if item["category"] in categories
    ][:10]

    selected_categories = {
        item["category"]
        for item in selected
    }

    required = REQUIRED_CATEGORIES.get(
        intent,
        set()
    )

    insufficient = (
        not selected
        or not required.issubset(
            selected_categories
        )
    )

    return {
        "selected_evidence": selected,

        "insufficient_evidence": insufficient,

        "model": None,

        "metrics": None,

        "prompt_metadata": None,

        "selection_method": (
            "deterministic_fallback"
        )
    }

def select_evidence_reliably(
    question,
    evidence_catalog,
    client=None
):

    question = validate_question(question)

    attempts = []

    started_at = time.perf_counter()

    if client is None:

        client = OllamaClient()

    def finish(result):

        result["attempts"] = attempts

        result["attempt_count"] = len(
            attempts
        )

        result["fallback_used"] = (
            result["selection_method"]
            == "deterministic_fallback"
        )

        result["total_selection_time_ms"] = round(
            (time.perf_counter() - started_at)
            * 1000,
            2
        )

        return result

    if classify_business_intent(
        question
    ) == "unsupported":

        return finish(
            deterministic_fallback(
                question,
                evidence_catalog
            )
        )

    try:

        validate_catalog_size(
            evidence_catalog
        )

    except ContextBudgetError:

        return finish(
            deterministic_fallback(
                question,
                evidence_catalog
            )
        )

    feedback = None

    for attempt in range(
        1,
        MAX_LLM_ATTEMPTS + 1
    ):

        max_tokens = (
            INITIAL_OUTPUT_TOKENS
            if attempt == 1
            else RETRY_OUTPUT_TOKENS
        )

        payload = {
            "question": question,

            "available_evidence": (
                evidence_catalog
            )
        }

        if feedback:

            payload["validation_feedback"] = (
                feedback
            )

            payload["retry_instruction"] = (
                "Correct the previous validation "
                "failure and return valid JSON."
            )

        prompt = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False
        )

        record = {
            "attempt": attempt,
            "max_tokens": max_tokens,
            "status": "started",
            "error": None
        }

        attempts.append(record)

        try:

            budget = validate_context_budget(
                system_prompt=(
                    get_system_prompt(
                        "evidence_selection"
                    )
                    + json.dumps(
                        EvidenceSelectionResponse
                        .model_json_schema()
                    )
                    + "Return valid JSON matching the schema."
                ),

                user_prompt=prompt,

                output_tokens=max_tokens
            )

            record["context_budget"] = budget

            result = generate_structured(
                prompt=prompt,

                task="evidence_selection",

                response_model=(
                    EvidenceSelectionResponse
                ),

                client=client,

                temperature=0.1,

                max_tokens=max_tokens
            )

            record["metrics"] = result[
                "metrics"
            ]

            data = result["data"]

            selected = validate_evidence_selection(
                data["evidence_ids"],
                evidence_catalog
            )

            validate_semantic_selection(
                question=question,

                selected_evidence=selected,

                evidence_catalog=evidence_catalog,

                insufficient_evidence=data[
                    "insufficient_evidence"
                ]
            )

            record["status"] = "success"

            return finish({
                "selected_evidence": selected,

                "insufficient_evidence": data[
                    "insufficient_evidence"
                ],

                "model": result["model"],

                "metrics": result["metrics"],

                "prompt_metadata": result[
                    "prompt_metadata"
                ],

                "selection_method": (
                    "validated_llm_selection"
                )
            })

        except (
            StructuredOutputError,
            EvidenceValidationError
        ) as exc:

            feedback = str(exc)[:500]

            record["status"] = (
                "validation_failed"
            )

            record["error"] = feedback

        except (
            LLMConnectionError,
            ContextBudgetError
        ) as exc:

            record["status"] = (
                "unavailable"
            )

            record["error"] = str(exc)

            break

        except LLMServiceError as exc:

            record["status"] = (
                "inference_failed"
            )

            record["error"] = str(exc)

            break

    return finish(
        deterministic_fallback(
            question,
            evidence_catalog
        )
    )
