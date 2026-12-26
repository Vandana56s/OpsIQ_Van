
import json
import time

from config.rag_config import (
    RAG_MAX_REVIEW_SOURCES,
    RAG_REVIEW_OUTPUT_TOKENS,
)

from backend.schemas.rag_schemas import (
    RAGSourceReview,
)

from backend.services.structured_llm_service import (
    generate_structured,
)

from backend.services.llm_service import (
    LLMServiceError,
)

from backend.services.context_service import (
    validate_context_budget,
    ContextBudgetError,
)

from backend.services.prompt_service import (
    get_system_prompt,
)


def review_single_source(
    question,
    source,
    client=None
):

    payload = {
        "question": question,

        "passage": {
            "document": source["document_title"],

            "section": source["section_title"],

            "content": source["content"]
        }
    }

    prompt = json.dumps(
        payload,
        ensure_ascii=False
    )

    system_prompt = (
        get_system_prompt("rag_review")
        + "\n"
        + json.dumps(
            RAGSourceReview.model_json_schema()
        )
    )

    validate_context_budget(
        system_prompt,
        prompt,
        output_tokens=RAG_REVIEW_OUTPUT_TOKENS
    )

    result = generate_structured(
        prompt=prompt,

        task="rag_review",

        response_model=RAGSourceReview,

        client=client,

        max_tokens=RAG_REVIEW_OUTPUT_TOKENS
    )

    return {
        "source_id": source["source_id"],

        "supports_answer": (
            result["data"]["supports_answer"]
        ),

        "model": result["model"],

        "metrics": result["metrics"]
    }


def review_sources(
    question,
    sources,
    client=None
):

    start = time.perf_counter()

    reviews = []

    selected = []

    error = None

    for source in sources[:RAG_MAX_REVIEW_SOURCES]:

        try:

            review = review_single_source(
                question,
                source,
                client=client
            )

            reviews.append(review)

            if review["supports_answer"]:

                selected.append(source)

                break

        except (
            LLMServiceError,
            ContextBudgetError
        ) as exc:

            error = str(exc)

            break

    return {
        "answerable": bool(selected),

        "selected_sources": selected,

        "reviews": reviews,

        "review_count": len(reviews),

        "error": error,

        "execution_time_ms": round(
            (time.perf_counter() - start)
            * 1000,
            2
        )
    }
