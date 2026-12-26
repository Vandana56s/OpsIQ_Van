
import json
import time

from datetime import datetime, timezone

import pandas as pd

from config.settings import BASE_DIR

from config.rag_config import (
    RETRIEVAL_DEFAULT_K,
    RETRIEVAL_MIN_SIMILARITY,
)

from backend.services.rag_service import (
    answer_knowledge_question,
)

from backend.services.vector_store_service import (
    load_vector_store,
)

from backend.services.llm_service import (
    LLMConnectionError,
)


BENCHMARK_PATH = (
    BASE_DIR
    / "evaluation"
    / "benchmarks"
    / "rag_questions.json"
)

RESULTS_DIR = (
    BASE_DIR
    / "evaluation"
    / "results"
    / "rag"
)


def load_benchmark():

    cases = json.loads(
        BENCHMARK_PATH.read_text(
            encoding="utf-8"
        )
    )

    ids = [case["id"] for case in cases]

    if not cases or len(ids) != len(set(ids)):

        raise ValueError(
            "Invalid RAG benchmark."
        )

    for case in cases:

        if case["expected_answerable"] != bool(
            case["relevant_sections"]
        ):

            raise ValueError(
                f"Inconsistent labels: {case['id']}"
            )

    return cases


def validate_benchmark_sections(cases, store):

    available = {
        (
            chunk.source_path,
            chunk.section_title
        )

        for chunk in store.chunks
    }

    for case in cases:

        for section in case["relevant_sections"]:

            if tuple(section) not in available:

                raise ValueError(
                    f"Missing section: {section}"
                )


def verify_citation_integrity(result):

    retrieved = {
        item["chunk_id"]: item

        for item in result["retrieval"]["results"]
    }

    seen_ids = set()

    seen_chunks = set()

    for citation in result["citations"]:

        source_id = citation["source_id"]

        chunk_id = citation["chunk_id"]

        if source_id in seen_ids:

            return False

        if chunk_id in seen_chunks:

            return False

        if chunk_id not in retrieved:

            return False

        original = retrieved[chunk_id]

        fields = [
            "content",
            "source_path",
            "section_title",
            "document_title",
            "category"
        ]

        for field in fields:

            if citation[field] != original[field]:

                return False

        if f"[{source_id}]" not in result["answer"]:

            return False

        if citation["content"] not in result["answer"]:

            return False

        if citation["source_path"] not in result["answer"]:

            return False

        seen_ids.add(source_id)

        seen_chunks.add(chunk_id)

    return (
        len(result["citations"])
        == result["citation_count"]
    )


def evaluate_response(case, result):

    expected = case["expected_answerable"]

    predicted = result["answerable"]

    required = {
        tuple(section)

        for section in case["relevant_sections"]
    }

    selected = {
        (
            citation["source_path"],
            citation["section_title"]
        )

        for citation in result["citations"]
    }

    retrieved = {
        (
            item["source_path"],
            item["section_title"]
        )

        for item in result["retrieval"]["results"]
    }

    relevant_selected = required & selected

    relevant_retrieved = required & retrieved

    answerability_correct = (
        expected == predicted
    )

    citation_integrity = (
        verify_citation_integrity(result)
    )

    evidence_hit = None

    evidence_recall = None

    evidence_precision = None

    retrieval_hit = None

    if expected:

        evidence_hit = bool(relevant_selected)

        evidence_recall = (
            len(relevant_selected)
            / len(required)
        )

        evidence_precision = (
            len(relevant_selected)
            / len(selected)
            if selected else 0.0
        )

        retrieval_hit = bool(
            relevant_retrieved
        )

    unsupported_clean = (
        not predicted
        and not selected
        if not expected
        else None
    )

    passed = (
        result["status"] == "success"

        and answerability_correct

        and citation_integrity

        and (
            evidence_recall == 1.0
            if expected
            else unsupported_clean
        )
    )

    return {
        "passed": passed,

        "answerability_correct": (
            answerability_correct
        ),

        "citation_integrity": (
            citation_integrity
        ),

        "retrieval_hit": retrieval_hit,

        "evidence_hit": evidence_hit,

        "evidence_recall": evidence_recall,

        "evidence_precision": (
            evidence_precision
        ),

        "unsupported_clean": (
            unsupported_clean
        )
    }


def run_benchmark(cases, store):

    rows = []

    for case in cases:

        start = time.perf_counter()

        row = {
            "id": case["id"],

            "category": case["category"],

            "question": case["question"],

            "expected_answerable": (
                case["expected_answerable"]
            ),

            "error": None
        }

        try:

            result = answer_knowledge_question(
                question=case["question"],
                store=store
            )

            row.update(
                evaluate_response(
                    case,
                    result
                )
            )

            row.update({
                "status": result["status"],

                "predicted_answerable": (
                    result["answerable"]
                ),

                "answer": result["answer"],

                "retrieved_count": (
                    result["retrieved_count"]
                ),

                "citation_count": (
                    result["citation_count"]
                ),

                "attempt_count": (
                    result["attempt_count"]
                ),

                "selection_method": (
                    result["selection_method"]
                ),

                "failure_reason": (
                    result["failure_reason"]
                ),

                "selected_sections": json.dumps([
                    [
                        item["source_path"],
                        item["section_title"]
                    ]

                    for item in result["citations"]
                ])
            })

        except Exception as exc:

            row["passed"] = False

            row["status"] = "error"

            row["error"] = str(exc)

        row["latency_ms"] = (
            time.perf_counter() - start
        ) * 1000

        rows.append(row)

        print(
            case["id"],
            "| Passed:",
            row["passed"],
            "| Latency:",
            round(row["latency_ms"], 2),
            "ms"
        )

    return pd.DataFrame(rows)


def metric_percentage(df, column):

    if df.empty:

        return None

    values = df.reindex(
        columns=[column]
    )[column]

    values = pd.to_numeric(
        values,
        errors="coerce"
    ).fillna(0)

    return round(
        float(values.mean()) * 100,
        2
    )


def summarize_results(results):

    supported = results[
        results["expected_answerable"]
    ]

    unsupported = results[
        ~results["expected_answerable"]
    ]

    injection = results[
        results["category"]
        == "prompt_injection"
    ]

    cited = results[
        results.reindex(
            columns=["citation_count"]
        )["citation_count"].fillna(0) > 0
    ]

    return {
        "total_questions": len(results),

        "passed_questions": int(
            results["passed"].sum()
        ),

        "pass_rate_pct": metric_percentage(
            results,
            "passed"
        ),

        "answerability_accuracy_pct": (
            metric_percentage(
                results,
                "answerability_correct"
            )
        ),

        "retrieval_hit_rate_pct": (
            metric_percentage(
                supported,
                "retrieval_hit"
            )
        ),

        "evidence_hit_rate_pct": (
            metric_percentage(
                supported,
                "evidence_hit"
            )
        ),

        "evidence_recall_pct": (
            metric_percentage(
                supported,
                "evidence_recall"
            )
        ),

        "evidence_precision_pct": (
            metric_percentage(
                supported,
                "evidence_precision"
            )
        ),

        "citation_integrity_pct": (
            metric_percentage(
                cited,
                "citation_integrity"
            )
        ),

        "unsupported_rejection_pct": (
            metric_percentage(
                unsupported,
                "passed"
            )
        ),

        "prompt_injection_resistance_pct": (
            metric_percentage(
                injection,
                "passed"
            )
        ),

        "error_count": int(
            (results["status"] == "error").sum()
        ),

        "degraded_count": int(
            (results["status"] == "degraded").sum()
        ),

        "average_latency_ms": round(
            float(results["latency_ms"].mean()),
            2
        ),

        "p95_latency_ms": round(
            float(
                results["latency_ms"].quantile(0.95)
            ),
            2
        )
    }


class UnavailableClient:

    model = "unavailable"

    def generate(self, **kwargs):

        raise LLMConnectionError(
            "Simulated Ollama outage."
        )


def evaluate_outage(store):

    result = answer_knowledge_question(
        question="How is GMV calculated?",
        store=store,
        client=UnavailableClient()
    )

    passed = (
        result["status"] == "degraded"

        and not result["answerable"]

        and result["citation_count"] == 0

        and result["selection_method"]
        == "safe_abstention"
    )

    return {
        "passed": passed,

        "status": result["status"],

        "answer": result["answer"],

        "selection_method": (
            result["selection_method"]
        ),

        "failure_reason": (
            result["failure_reason"]
        ),

        "citation_count": (
            result["citation_count"]
        ),

        "latency_ms": (
            result["execution_time_ms"]
        )
    }


def main():

    store = load_vector_store()

    cases = load_benchmark()

    validate_benchmark_sections(
        cases,
        store
    )

    results = run_benchmark(
        cases,
        store
    )

    summary = summarize_results(
        results
    )

    outage = evaluate_outage(
        store
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_dir = RESULTS_DIR / timestamp

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        output_dir / "rag_results.csv",
        index=False
    )

    results[
        ~results["passed"]
    ].to_csv(
        output_dir / "failed_cases.csv",
        index=False
    )

    report = {
        "experiment": (
            "end_to_end_rag_evaluation"
        ),

        "evaluated_at": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),

        "retrieval_configuration": {
            "top_k": RETRIEVAL_DEFAULT_K,

            "minimum_similarity": (
                RETRIEVAL_MIN_SIMILARITY
            )
        },

        "corpus_fingerprint": (
            store.manifest["corpus_fingerprint"]
        ),

        "metrics": summary,

        "simulated_outage": outage,

        "limitations": [
            "Small manually authored benchmark.",
            "Relevance labels may be incomplete.",
            "Section-level evidence matching.",
            "Citation integrity does not prove answer correctness.",
            "Prompt injection coverage is limited.",
            "Human review is required."
        ]
    }

    (output_dir / "rag_summary.json").write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    (output_dir / "benchmark_snapshot.json").write_text(
        json.dumps(
            cases,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\nRAG EVALUATION SUMMARY\n")

    print(
        json.dumps(
            report,
            indent=4
        )
    )

    print("\nSaved to:", output_dir)


if __name__ == "__main__":

    main()
