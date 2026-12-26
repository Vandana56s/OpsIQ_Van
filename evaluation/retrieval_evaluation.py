
import json
import time

from datetime import datetime, timezone

import pandas as pd

from config.settings import BASE_DIR

from config.rag_config import (
    RETRIEVAL_CANDIDATE_K,
    RETRIEVAL_EVALUATION_K,
    RETRIEVAL_EVALUATION_THRESHOLDS,
)

from backend.services.vector_store_service import (
    load_vector_store,
    search_vector_store,
)

from backend.services.retrieval_service import (
    filter_candidates,
)

from evaluation.retrieval_metrics import (
    evaluate_ranking,
)


BENCHMARK_PATH = (
    BASE_DIR
    / "evaluation"
    / "benchmarks"
    / "retrieval_questions.json"
)

RESULTS_DIR = (
    BASE_DIR
    / "evaluation"
    / "results"
    / "retrieval"
)


def load_benchmark():

    cases = json.loads(
        BENCHMARK_PATH.read_text(
            encoding="utf-8"
        )
    )

    ids = [
        case["id"]
        for case in cases
    ]

    if not cases or len(ids) != len(set(ids)):

        raise ValueError(
            "Invalid retrieval benchmark."
        )

    return cases


def resolve_relevant_ids(case, store):

    relevant_ids = set()

    for source_path, section_title in (
        case["relevant_sections"]
    ):

        matches = [
            chunk.chunk_id

            for chunk in store.chunks

            if chunk.source_path == source_path

            and chunk.section_title == section_title
        ]

        if not matches:

            raise ValueError(
                f"Missing benchmark section: "
                f"{source_path} | {section_title}"
            )

        relevant_ids.update(matches)

    return relevant_ids


def run_evaluation():

    store = load_vector_store()

    cases = load_benchmark()

    rows = []

    for case in cases:

        relevant_ids = resolve_relevant_ids(
            case,
            store
        )

        start = time.perf_counter()

        candidates = search_vector_store(
            query=case["question"],
            store=store,
            top_k=RETRIEVAL_CANDIDATE_K
        )

        latency = (
            time.perf_counter() - start
        ) * 1000

        supported = bool(relevant_ids)

        for k in RETRIEVAL_EVALUATION_K:

            for threshold in (
                RETRIEVAL_EVALUATION_THRESHOLDS
            ):

                selected = filter_candidates(
                    candidates,
                    top_k=k,
                    min_similarity=threshold
                )

                retrieved_ids = [
                    item["chunk_id"]
                    for item in selected
                ]

                row = {
                    "question_id": case["id"],

                    "question": case["question"],

                    "supported": supported,

                    "top_k": k,

                    "threshold": threshold,

                    "retrieved_count": len(selected),

                    "rejected": not bool(selected),

                    "search_latency_ms": latency,

                    "top_score": (
                        candidates[0]["similarity_score"]
                        if candidates else None
                    ),

                    "retrieved_sections": " | ".join(
                        item["section_title"]
                        for item in selected
                    )
                }

                if supported:

                    row.update(
                        evaluate_ranking(
                            retrieved_ids,
                            relevant_ids,
                            k
                        )
                    )

                rows.append(row)

        print(
            "Evaluated:",
            case["id"],
            case["question"]
        )

    return pd.DataFrame(rows)


def summarize_results(results):

    summaries = []

    groups = results.groupby(
        ["top_k", "threshold"]
    )

    for (k, threshold), group in groups:

        supported = group[
            group["supported"]
        ]

        unsupported = group[
            ~group["supported"]
        ]

        hit_rate = supported[
            "hit_rate"
        ].mean()

        rejection_rate = unsupported[
            "rejected"
        ].mean()

        balanced_score = (
            hit_rate + rejection_rate
        ) / 2

        summaries.append({
            "top_k": int(k),

            "threshold": float(threshold),

            "precision_at_k": supported[
                "precision_at_k"
            ].mean(),

            "recall_at_k": supported[
                "recall_at_k"
            ].mean(),

            "hit_rate": hit_rate,

            "mrr": supported[
                "reciprocal_rank"
            ].mean(),

            "ndcg_at_k": supported[
                "ndcg_at_k"
            ].mean(),

            "unsupported_rejection_rate": (
                rejection_rate
            ),

            "supported_rejection_rate": (
                supported["rejected"].mean()
            ),

            "average_retrieved_chunks": (
                group["retrieved_count"].mean()
            ),

            "balanced_score": balanced_score
        })

    return pd.DataFrame(
        summaries
    ).sort_values(
        [
            "balanced_score",
            "ndcg_at_k",
            "top_k"
        ],
        ascending=[
            False,
            False,
            True
        ]
    )


def main():

    results = run_evaluation()

    summary = summarize_results(results)

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_dir = RESULTS_DIR / timestamp

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output_dir / "retrieval_results.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "configuration_comparison.csv",
        index=False
    )

    best = summary.iloc[0].to_dict()

    report = {
        "benchmark_questions": (
            results["question_id"].nunique()
        ),

        "configurations_evaluated": len(summary),

        "recommended_configuration": best,

        "selection_metric": (
            "balanced_hit_and_rejection_rate"
        ),

        "limitations": [
            "Small manually authored benchmark.",
            "Relevance labels may be incomplete.",
            "Configuration selected on development data.",
            "Similarity does not establish answerability."
        ]
    }

    (output_dir / "retrieval_summary.json").write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\nTOP CONFIGURATIONS")

    print(
        summary.head(10).to_string(
            index=False
        )
    )

    print("\nRECOMMENDED CONFIGURATION")

    print(
        json.dumps(
            best,
            indent=4
        )
    )

    print("\nSaved to:", output_dir)


if __name__ == "__main__":

    main()
