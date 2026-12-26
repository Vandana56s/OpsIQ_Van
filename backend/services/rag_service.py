
import json
import time


from config.rag_config import (
    RAG_ENABLE_SECONDARY_REVIEW,
)

from backend.services.rag_review_service import (
    review_sources,
)

from config.rag_config import (
    RAG_SCHEMA_VERSION,
    RAG_MAX_SOURCES,
    RAG_MAX_QUESTION_CHARACTERS,
    RAG_MAX_OUTPUT_TOKENS,
    RAG_MAX_ATTEMPTS,
    RAG_INSUFFICIENT_ANSWER,
    RETRIEVAL_DEFAULT_K,
    RETRIEVAL_MIN_SIMILARITY,
)

from backend.schemas.rag_schemas import (
    RAGEvidenceSelection,
)

from backend.services.retrieval_service import (
    retrieve_documents,
)

from backend.services.structured_llm_service import (
    generate_structured,
    StructuredOutputError,
)

from backend.services.llm_service import (
    LLMServiceError,
)

from backend.services.prompt_service import (
    get_system_prompt,
)

from backend.services.context_service import (
    validate_context_budget,
    ContextBudgetError,
)


class RAGEvidenceError(ValueError):
    pass



def validate_rag_question(question):

    if not isinstance(question, str):

        raise TypeError(
            "Question must be a string."
        )

    question = question.strip()

    if not question:

        raise ValueError(
            "Question cannot be empty."
        )

    if len(question) > (
        RAG_MAX_QUESTION_CHARACTERS
    ):

        raise ValueError(
            "Question exceeds maximum length."
        )

    return question


def prepare_sources(results):

    sources = []

    seen = set()

    for result in results:

        chunk_id = result["chunk_id"]

        if chunk_id in seen:

            continue

        seen.add(chunk_id)

        source = {
            "source_id": (
                f"S{len(sources) + 1}"
            ),

            "chunk_id": chunk_id,

            "document_title": (
                result["document_title"]
            ),

            "section_title": (
                result["section_title"]
            ),

            "source_path": (
                result["source_path"]
            ),

            "category": result["category"],

            "similarity_score": (
                result["similarity_score"]
            ),

            "content": result["content"]
        }

        sources.append(source)

        if len(sources) >= RAG_MAX_SOURCES:

            break

    return sources


def build_rag_prompt(
    question,
    sources,
    feedback=None
):

    payload = {
        "question": question,

        "available_sources": [
            {
                "source_id": source["source_id"],

                "document": (
                    source["document_title"]
                ),

                "section": (
                    source["section_title"]
                ),

                "content": source["content"]
            }

            for source in sources
        ]
    }

    if feedback:

        payload["validation_feedback"] = (
            feedback[:500]
        )

    return json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    )


def validate_rag_selection(
    selection,
    sources
):

    answerable = selection["answerable"]

    selected_ids = selection["source_ids"]

    source_map = {
        source["source_id"]: source

        for source in sources
    }

    if len(selected_ids) != len(
        set(selected_ids)
    ):

        raise RAGEvidenceError(
            "Duplicate source identifiers."
        )

    if answerable and not selected_ids:

        raise RAGEvidenceError(
            "Answerable response requires evidence."
        )

    if not answerable and selected_ids:

        raise RAGEvidenceError(
            "Unanswerable response must not "
            "select sources."
        )

    selected = []

    for source_id in selected_ids:

        if source_id not in source_map:

            raise RAGEvidenceError(
                f"Unknown source ID: {source_id}"
            )

        selected.append(
            source_map[source_id]
        )

    return selected


def select_rag_evidence(
    question,
    sources,
    client=None
):

    attempts = []

    feedback = None

    for attempt in range(
        1,
        RAG_MAX_ATTEMPTS + 1
    ):

        prompt = build_rag_prompt(
            question,
            sources,
            feedback=feedback
        )

        record = {
            "attempt": attempt,
            "status": "started",
            "error": None
        }

        attempts.append(record)

        try:

            system_prompt = (
                get_system_prompt("rag_evidence")
                + "\n"
                + json.dumps(
                    RAGEvidenceSelection
                    .model_json_schema()
                )
                + "\nReturn exactly the required JSON."
            )

            validate_context_budget(
                system_prompt,
                prompt,
                output_tokens=RAG_MAX_OUTPUT_TOKENS
            )

            response = generate_structured(
                prompt=prompt,

                task="rag_evidence",

                response_model=RAGEvidenceSelection,

                client=client,

                max_tokens=RAG_MAX_OUTPUT_TOKENS
            )

            selection = response["data"]

            selected = validate_rag_selection(
                selection,
                sources
            )

            record["status"] = "success"

            return {
                "answerable": (
                    selection["answerable"]
                ),

                "selected_sources": selected,

                "attempts": attempts,

                "model": response["model"],

                "metrics": response["metrics"],

                "selection_method": (
                    "validated_llm_selection"
                ),

                "failure_reason": None
            }

        except (
            StructuredOutputError,
            RAGEvidenceError
        ) as exc:

            feedback = str(exc)

            record["status"] = (
                "validation_failed"
            )

            record["error"] = feedback

        except (
            LLMServiceError,
            ContextBudgetError
        ) as exc:

            record["status"] = "unavailable"

            record["error"] = str(exc)

            break

    return {
        "answerable": False,

        "selected_sources": [],

        "attempts": attempts,

        "model": None,

        "metrics": None,

        "selection_method": "safe_abstention",

        "failure_reason": (
            attempts[-1]["error"]
        )
    }


def render_rag_answer(
    selected_sources,
    answerable
):

    if not answerable or not selected_sources:

        return RAG_INSUFFICIENT_ANSWER

    sections = [
        "Based on the available OpsIQ "
        "knowledge documents:"
    ]

    for source in selected_sources:

        sections.append(
            f"**{source['section_title']}**\n\n"
            f"{source['content']} "
            f"[{source['source_id']}]"
        )

    sections.append("**Sources**")

    for source in selected_sources:

        sections.append(
            f"[{source['source_id']}] "
            f"{source['source_path']} — "
            f"{source['section_title']}"
        )

    sections.append(
        "Note: OpsIQ uses historical Olist data "
        "and demonstration business policies. "
        "These policies are not official "
        "Olist policies."
    )

    return "\n\n".join(sections)


def answer_knowledge_question(
    question,
    top_k=RETRIEVAL_DEFAULT_K,
    min_similarity=RETRIEVAL_MIN_SIMILARITY,
    category=None,
    store=None,
    model=None,
    tokenizer=None,
    client=None
):

    start = time.perf_counter()

    question = validate_rag_question(
        question
    )

    retrieval = retrieve_documents(
        question=question,

        top_k=top_k,

        min_similarity=min_similarity,

        category=category,

        store=store,

        model=model,

        tokenizer=tokenizer
    )

    sources = prepare_sources(
        retrieval["results"]
    )

    if not sources:

        selection = {
            "answerable": False,

            "selected_sources": [],

            "attempts": [],

            "model": None,

            "metrics": None,

            "selection_method": (
                "retrieval_abstention"
            ),

            "failure_reason": None
        }

    else:

        selection = select_rag_evidence(
            question,
            sources,
            client=client
        )
    secondary_review = None

    if (
        RAG_ENABLE_SECONDARY_REVIEW
        and sources
        and not selection["answerable"]
        and not selection["failure_reason"]
    ):

        secondary_review = review_sources(
            question,
            sources,
            client=client
        )

        if secondary_review["answerable"]:

            selection["answerable"] = True

            selection["selected_sources"] = (
                secondary_review["selected_sources"]
            )

            selection["selection_method"] = (
                "secondary_evidence_review"
            )

        elif secondary_review["error"]:

            selection["failure_reason"] = (
                secondary_review["error"]
            )

    answer = render_rag_answer(
        selection["selected_sources"],
        selection["answerable"]
    )

    if selection["failure_reason"]:

        answer = (
            "Evidence validation is currently "
            "unavailable. No verified answer "
            "could be produced."
        )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    return {
        "status": (
            "degraded"
            if selection["failure_reason"]
            else "success"
        ),

        "tool_name": "business_knowledge_rag",

        "schema_version": RAG_SCHEMA_VERSION,

        "question": question,

        "answer": answer,

        "answerable": selection["answerable"],

        "insufficient_evidence": (
            not selection["answerable"]
        ),

        "retrieved_count": len(sources),

        "citation_count": len(
            selection["selected_sources"]
        ),

        "citations": (
            selection["selected_sources"]
        ),

        "retrieval": retrieval,

        "selection_method": (
            selection["selection_method"]
        ),

        "attempt_count": len(
            selection["attempts"]
        ),

        "attempts": selection["attempts"],

        "model": selection["model"],

        "llm_metrics": selection["metrics"],

        "failure_reason": (
            selection["failure_reason"]
        ),

        "grounding_method": (
            "validated_extractive_evidence"
        ),

        "execution_time_ms": round(
            elapsed, 2
        ),
                "secondary_review": secondary_review,

        "secondary_review_used": (
            secondary_review is not None
        ),

        "secondary_review_count": (
            secondary_review["review_count"]
            if secondary_review else 0
        ),
    }
