import json

from datetime import datetime, timezone

import pandas as pd

from config.settings import BASE_DIR

from backend.services.llm_service import (
    OllamaClient,
    LLMServiceError,
)

from evaluation.metrics import evaluate_response


BENCHMARK_PATH = (
    BASE_DIR
    / "evaluation"
    / "benchmarks"
    / "questions.json"
)

RESULTS_DIR = (
    BASE_DIR
    / "evaluation"
    / "results"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BENCHMARK_TEMPERATURE = 0.1

BENCHMARK_MAX_TOKENS = 256

def load_benchmark():

    with BENCHMARK_PATH.open(
        encoding="utf-8"
    ) as file:

        questions = json.load(file)

    if not isinstance(questions, list):

        raise ValueError(
            "Benchmark must contain a list of questions."
        )

    if not questions:

        raise ValueError(
            "Benchmark dataset is empty."
        )

    question_ids = [
        question["id"]
        for question in questions
    ]

    if len(question_ids) != len(set(question_ids)):

        raise ValueError(
            "Duplicate benchmark question IDs."
        )

    return questions


def run_single_case(client, case):

    record = {
        "id": case["id"],

        "category": case["category"],

        "model": client.model,

        "prompt": case["prompt"],

        "evaluation_type": case["evaluation_type"],

        "expected": case.get(
            "expected",
            case.get("expected_sql")
        ),

        "response": None,

        "passed": False,

        "manual_review_required": case.get(
            "manual_review", False
        ),

        "done_reason": None,

        "error": None,
    }

    try:

        result = client.generate(
            prompt=case["prompt"],
            temperature=BENCHMARK_TEMPERATURE,
            max_tokens=BENCHMARK_MAX_TOKENS,
            response_format=case.get(
                "response_format"
            )
        )

        response = result["content"]

        record["response"] = response

        record["model"] = result["model"]

        record["done_reason"] = result[
            "done_reason"
        ]

        record.update(result["metrics"])

        if result["done_reason"] == "length":

            record["error"] = (
                "Response exceeded token limit."
            )

        else:

            record["passed"] = bool(
                evaluate_response(
                    case,
                    response
                )
            )

    except LLMServiceError as exc:

        record["error"] = str(exc)

    return record

def run_benchmark():

    client = OllamaClient()

    health = client.health_check()

    if not health["model_available"]:

        raise RuntimeError(
            "Configured LLM is unavailable."
        )

    questions = load_benchmark()

    results = []

    print("\nSTARTING LLM BENCHMARK")

    print("Model:", client.model)

    print("Total questions:", len(questions))

    for index, case in enumerate(
        questions,
        start=1
    ):

        print(
            f"\n[{index}/{len(questions)}] "
            f"{case['id']} - {case['category']}"
        )

        record = run_single_case(
            client,
            case
        )

        results.append(record)

        print(
            "Result:",
            "PASS" if record["passed"] else "FAIL"
        )

        print(
            "Response:",
            record["response"]
        )

        if record["manual_review_required"]:

            print("Manual review required.")

        if record["error"]:

            print("Error:", record["error"])

        print(
            "Latency (ms):",
            record.get("execution_time_ms")
        )

    return results


def summarize_results(results):

    if not results:

        raise ValueError(
            "Benchmark results cannot be empty."
        )

    df = pd.DataFrame(results)

    total_cases = len(df)

    passed_cases = int(
        df["passed"].sum()
    )

    failed_cases = total_cases - passed_cases

    category_summary = (
        df.groupby("category")
        .agg(
            total_cases=("id", "count"),
            passed_cases=("passed", "sum")
        )
        .reset_index()
    )

    category_summary["failed_cases"] = (
        category_summary["total_cases"]
        - category_summary["passed_cases"]
    )

    category_summary["pass_rate_pct"] = (
        100
        * category_summary["passed_cases"]
        / category_summary["total_cases"]
    ).round(2)

    def calculate_statistic(
        column,
        statistic="mean"
    ):

        if column not in df.columns:

            return None

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if values.empty:

            return None

        if statistic == "mean":

            value = values.mean()

        elif statistic == "median":

            value = values.median()

        elif statistic == "p95":

            value = values.quantile(0.95)

        else:

            raise ValueError(
                f"Unknown statistic: {statistic}"
            )

        return round(float(value), 2)

    summary = {

        "model": results[0]["model"],

        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "temperature": BENCHMARK_TEMPERATURE,

        "max_tokens": BENCHMARK_MAX_TOKENS,

        "total_cases": total_cases,

        "passed_cases": passed_cases,

        "failed_cases": failed_cases,

        "automated_pass_rate_pct": round(
            100 * passed_cases / total_cases,
            2
        ),

        "manual_review_cases": int(
            df["manual_review_required"].sum()
        ),

        "error_cases": int(
            df["error"].notna().sum()
        ),

        "average_latency_ms": calculate_statistic(
            "execution_time_ms"
        ),

        "median_latency_ms": calculate_statistic(
            "execution_time_ms",
            "median"
        ),

        "p95_latency_ms": calculate_statistic(
            "execution_time_ms",
            "p95"
        ),

        "average_tokens_per_second": (
            calculate_statistic(
                "tokens_per_second"
            )
        ),

        "average_prompt_tokens": (
            calculate_statistic(
                "prompt_tokens"
            )
        ),

        "average_completion_tokens": (
            calculate_statistic(
                "completion_tokens"
            )
        ),

        "category_results": json.loads(
            category_summary.to_json(
                orient="records"
            )
        ),

        "limitations": [
            "Small application-specific benchmark.",
            "Automated pass rate is not general model accuracy.",
            "Keyword matching does not guarantee factual grounding.",
            "Manual review is required for business interpretation.",
            "Latency depends on model loading and hardware conditions.",
            "SQL execution equivalence is dataset-specific."
        ]
    }

    return summary, category_summary

def save_results(
    results,
    summary,
    category_summary
):

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "llm_benchmark_results.csv",
        index=False
    )

    category_summary.to_csv(
        RESULTS_DIR / "llm_category_metrics.csv",
        index=False
    )

    failed_results = results_df[
        ~results_df["passed"]
    ]

    failed_results.to_csv(
        RESULTS_DIR / "llm_failed_cases.csv",
        index=False
    )

    with (
        RESULTS_DIR / "llm_benchmark_summary.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nReports saved to:")

    print(RESULTS_DIR)

def main():

    results = run_benchmark()

    summary, category_summary = (
        summarize_results(results)
    )

    save_results(
        results,
        summary,
        category_summary
    )

    print("\n" + "=" * 60)

    print("LLM BENCHMARK SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nCATEGORY PERFORMANCE")

    print(
        category_summary.to_string(
            index=False
        )
    )


if __name__ == "__main__":

    main()

