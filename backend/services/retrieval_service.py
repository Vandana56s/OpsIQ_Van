
import math
import time

from config.rag_config import (
    RETRIEVAL_MIN_SIMILARITY,
    RETRIEVAL_CANDIDATE_K,
    RETRIEVAL_DEFAULT_K,
    RETRIEVAL_MAX_K,
    RETRIEVAL_CATEGORIES,
)

from backend.services.vector_store_service import (
    load_vector_store,
    search_vector_store,
)


def validate_retrieval_settings(
    top_k,
    min_similarity,
    category=None
):

    if (
        type(top_k) is not int
        or not 1 <= top_k <= RETRIEVAL_MAX_K
    ):

        raise ValueError("Invalid top_k.")

    if (
        isinstance(min_similarity, bool)
        or not isinstance(min_similarity, (int, float))
        or not math.isfinite(min_similarity)
        or not -1 <= min_similarity <= 1
    ):

        raise ValueError(
            "Similarity must be between -1 and 1."
        )

    if (
        category is not None
        and category not in RETRIEVAL_CATEGORIES
    ):

        raise ValueError(
            "Unsupported document category."
        )


def filter_candidates(
    candidates,
    top_k=RETRIEVAL_DEFAULT_K,
    min_similarity=RETRIEVAL_MIN_SIMILARITY,
    category=None
):

    validate_retrieval_settings(
        top_k,
        min_similarity,
        category
    )

    selected = []

    seen_ids = set()

    seen_content = set()

    ranked = sorted(
        candidates,
        key=lambda item: item["similarity_score"],
        reverse=True
    )

    for candidate in ranked:

        if (
            candidate["similarity_score"]
            < min_similarity
        ):

            continue

        if (
            category is not None
            and candidate["category"] != category
        ):

            continue

        chunk_id = candidate["chunk_id"]

        normalized_content = " ".join(
            candidate["content"].lower().split()
        )

        if chunk_id in seen_ids:

            continue

        if normalized_content in seen_content:

            continue

        seen_ids.add(chunk_id)

        seen_content.add(normalized_content)

        result = dict(candidate)

        result["original_rank"] = (
            candidate["rank"]
        )

        result["rank"] = len(selected) + 1

        selected.append(result)

        if len(selected) >= top_k:

            break

    return selected


def retrieve_documents(
    question,
    top_k=RETRIEVAL_DEFAULT_K,
    min_similarity=RETRIEVAL_MIN_SIMILARITY,
    category=None,
    store=None,
    model=None,
    tokenizer=None
):

    start = time.perf_counter()

    validate_retrieval_settings(
        top_k,
        min_similarity,
        category
    )

    if not isinstance(question, str):

        raise TypeError(
            "Question must be a string."
        )

    question = question.strip()

    if not question:

        raise ValueError(
            "Question cannot be empty."
        )

    if store is None:

        store = load_vector_store()

    candidate_k = min(
        RETRIEVAL_CANDIDATE_K,
        store.index.ntotal
    )

    candidates = search_vector_store(
        query=question,
        store=store,
        top_k=candidate_k,
        model=model,
        tokenizer=tokenizer
    )

    selected = filter_candidates(
        candidates=candidates,
        top_k=top_k,
        min_similarity=min_similarity,
        category=category
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    return {
        "status": "success",

        "question": question,

        "retrieval_method": (
            "dense_semantic_search"
        ),

        "top_k": top_k,

        "minimum_similarity": min_similarity,

        "category_filter": category,

        "candidate_count": len(candidates),

        "retrieved_count": len(selected),

        "insufficient_evidence": (
            len(selected) == 0
        ),

        "results": selected,

        "execution_time_ms": round(
            elapsed, 2
        )
    }
