
import json
import time

from datetime import date, datetime, timezone

import pandas as pd

from config.settings import BASE_DIR

from backend.services.llm_service import (
    OllamaClient,
    LLMConnectionError,
)

from backend.services.grounded_response_service import (
    generate_grounded_business_response,
)

from backend.services.unified_rca import (
    get_rca_tool_response,
)

from backend.services.evidence_service import (
    build_evidence_catalog,
)


BENCHMARK_PATH = (
    BASE_DIR
    / "evaluation"
    / "benchmarks"
    / "grounded_questions.json"
)

RESULTS_DIR = (
    BASE_DIR
    / "evaluation"
    / "results"
    / "grounded"
)


def load_grounded_benchmark():

    cases = json.loads(
        BENCHMARK_PATH.read_text()
    )

    ids = [case["id"] for case in cases]

    if not cases or len(ids) != len(set(ids)):

        raise ValueError(
            "Invalid grounded benchmark."
        )

    return cases
def calculate_evidence_coverage(
    required_categories,
    selected_evidence
):

    required = set(required_categories)

    selected = {
        item["category"]
        for item in selected_evidence
    }

    if not required:

        return None

    matched = required.intersection(
        selected
    )

    return len(matched) / len(required)


def verify_evidence_integrity(
    selected_evidence,
    reference_catalog
):

    reference_map = {
        item["evidence_id"]: item
        for item in reference_catalog
    }

    selected_ids = [
        item["evidence_id"]
        for item in selected_evidence
    ]

    if len(selected_ids) != len(set(selected_ids)):

        return False

    return all(
        item["evidence_id"] in reference_map
        and item == reference_map[item["evidence_id"]]
        for item in selected_evidence
    )


def evaluate_grounded_response(
    case,
    result,
    reference_catalog
):

    selected = result["selected_evidence"]

    coverage = calculate_evidence_coverage(
        case["required_categories"],
        selected
    )

    integrity_passed = verify_evidence_integrity(
        selected,
        reference_catalog
    )

    abstention_correct = (
        result["insufficient_evidence"]
        == case["expected_insufficient"]
    )

    coverage_passed = (
        coverage is None
        or coverage == 1.0
    )

    unsupported_clean = (
        not case["expected_insufficient"]
        or len(selected) == 0
    )

    answer = result["answer"]

    rendered_evidence_passed = all(
        item["statement"] in answer
        and f"[{item['evidence_id']}]" in answer
        for item in selected
    )

    historical_passed = (
        result.get("historical_demo") is True
    )

    passed = all([
        integrity_passed,
        abstention_correct,
        coverage_passed,
        unsupported_clean,
        rendered_evidence_passed,
        historical_passed
    ])

    return {
        "passed": passed,

        "evidence_coverage": coverage,

        "evidence_integrity_passed": (
            integrity_passed
        ),

        "abstention_correct": (
            abstention_correct
        ),

        "unsupported_clean": (
            unsupported_clean
        ),

        "rendered_evidence_passed": (
            rendered_evidence_passed
        ),

        "historical_passed": historical_passed
    }


def run_grounded_case(
    case,
    reference_catalog,
    client=None
):

    start = time.perf_counter()

    record = {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "target_date": case["target_date"],
        "expected_insufficient": (
            case["expected_insufficient"]
        ),
        "passed": False,
        "error": None
    }

    try:

        result = generate_grounded_business_response(
            question=case["question"],
            target_date=date.fromisoformat(
                case["target_date"]
            ),
            client=client
        )

        record.update(
            evaluate_grounded_response(
                case,
                result,
                reference_catalog
            )
        )

        record.update({
            "answer": result["answer"],

            "selected_evidence_ids": [
                item["evidence_id"]
                for item in result["selected_evidence"]
            ],

            "selected_categories": [
                item["category"]
                for item in result["selected_evidence"]
            ],

            "insufficient_evidence": (
                result["insufficient_evidence"]
            ),

            "attempt_count": result["attempt_count"],

            "fallback_used": result["fallback_used"],

            "selection_method": result["selection_method"],

            "attempts": result["attempts"],

            "selection_time_ms": (
                result["total_selection_time_ms"]
            )
        })

    except Exception as exc:

        record["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    record["end_to_end_latency_ms"] = round(
        (time.perf_counter() - start) * 1000,
        2
    )

    return record

class UnavailableClient:

    model = "unavailable"

    def generate(self, **kwargs):

        raise LLMConnectionError(
            "Simulated Ollama connection failure."
        )


def run_grounded_benchmark(
    mode="normal"
):

    if mode not in {"normal", "offline"}:

        raise ValueError(
            "Invalid evaluation mode."
        )

    cases = load_grounded_benchmark()

    client = (
        OllamaClient()
        if mode == "normal"
        else UnavailableClient()
    )

    reference_catalogs = {}

    for case in cases:

        target_date = case["target_date"]

        if target_date not in reference_catalogs:

            rca = get_rca_tool_response(
                date.fromisoformat(target_date)
            )

            reference_catalogs[target_date] = (
                build_evidence_catalog(rca)
            )

    results = []

    for index, case in enumerate(cases):

        print(
            f"[{index + 1}/{len(cases)}]",
            mode,
            case["id"]
        )

        result = run_grounded_case(
            case=case,

            reference_catalog=reference_catalogs[
                case["target_date"]
            ],

            client=client
        )

        result["mode"] = mode

        results.append(result)

        print(
            "Passed:", result["passed"],
            "| Fallback:", result.get("fallback_used"),
            "| Attempts:", result.get("attempt_count"),
            "| Error:", result["error"]
        )

    return results


def percentage(numerator, denominator):

    if denominator == 0:

        return None

    return round(
        numerator / denominator * 100,
        2
    )


def summarize_grounded_results(results):

    total = len(results)

    completed = [
        row for row in results
        if row["error"] is None
    ]

    supported = [
        row for row in completed
        if not row["expected_insufficient"]
    ]

    unsupported = [
        row for row in completed
        if row["expected_insufficient"]
    ]

    llm_attempted = [
        row for row in completed
        if row["attempt_count"] > 0
    ]

    retried = [
        row for row in completed
        if row["attempt_count"] > 1
    ]

    coverage_values = [
        row["evidence_coverage"]
        for row in supported
        if row["evidence_coverage"] is not None
    ]

    latency = pd.Series([
        row["end_to_end_latency_ms"]
        for row in results
    ], dtype=float)

    return {
        "total_cases": total,

        "passed_cases": sum(
            row["passed"] for row in results
        ),

        "pass_rate_pct": percentage(
            sum(row["passed"] for row in results),
            total
        ),

        "error_cases": total - len(completed),

        "mean_evidence_coverage_pct": (
            round(
                sum(coverage_values)
                / len(coverage_values) * 100,
                2
            )
            if coverage_values else None
        ),

        "evidence_integrity_pct": percentage(
            sum(
                row["evidence_integrity_passed"]
                for row in completed
            ),
            len(completed)
        ),

        "unsupported_rejection_pct": percentage(
            sum(
                row["abstention_correct"]
                and row["unsupported_clean"]
                for row in unsupported
            ),
            len(unsupported)
        ),

        "first_attempt_success_pct": percentage(
            sum(
                row["attempt_count"] == 1
                and not row["fallback_used"]
                for row in llm_attempted
            ),
            len(llm_attempted)
        ),

        "retry_rate_pct": percentage(
            len(retried),
            len(llm_attempted)
        ),

        "retry_recovery_pct": percentage(
            sum(
                not row["fallback_used"]
                for row in retried
            ),
            len(retried)
        ),

        "fallback_rate_pct": percentage(
            sum(
                row["fallback_used"]
                for row in completed
            ),
            len(completed)
        ),

        "supported_fallback_rate_pct": percentage(
            sum(
                row["fallback_used"]
                for row in supported
            ),
            len(supported)
        ),

        "average_latency_ms": (
            round(float(latency.mean()), 2)
            if total else None
        ),

        "p95_latency_ms": (
            round(float(latency.quantile(0.95)), 2)
            if total else None
        )
    }



def main():

    normal_results = run_grounded_benchmark(
        mode="normal"
    )

    offline_results = run_grounded_benchmark(
        mode="offline"
    )

    normal_summary = summarize_grounded_results(
        normal_results
    )

    offline_summary = summarize_grounded_results(
        offline_results
    )

    summary = {
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "experiment": (
            "grounded_response_reliability"
        ),

        "normal_operation": normal_summary,

        "simulated_outage": offline_summary,

        "limitations": [
            "Small development-oriented benchmark.",

            "Reference evidence comes from the "
            "same deterministic analytical engine.",

            "Evidence coverage does not guarantee "
            "complete semantic correctness.",

            "Unsupported questions include "
            "known keyword-based rules.",

            "The offline scenario simulates "
            "connection failure."
        ]
    }

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    run_dir = RESULTS_DIR / run_id

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    all_results = (
        normal_results + offline_results
    )

    pd.DataFrame(all_results).to_csv(
        run_dir / "grounded_results.csv",
        index=False
    )

    pd.DataFrame([
        row for row in all_results
        if not row["passed"]
    ]).to_csv(
        run_dir / "failed_cases.csv",
        index=False
    )

    (run_dir / "grounded_summary.json").write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        )
    )

    (run_dir / "benchmark_snapshot.json").write_bytes(
        BENCHMARK_PATH.read_bytes()
    )

    print("\nGROUNDED EVALUATION SUMMARY")

    print(json.dumps(
        summary,
        indent=4
    ))

    print("\nReports saved to:", run_dir)


if __name__ == "__main__":

    main()

