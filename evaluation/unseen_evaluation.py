import json
import hashlib

from datetime import datetime, timezone

import pandas as pd

from config.settings import BASE_DIR

from backend.services.llm_service import (
    OllamaClient,
)

from backend.services.prompt_service import (
    get_prompt_metadata,
)

from evaluation.runner import (
    load_benchmark,
    run_single_case,
)

from evaluation.prompt_comparison import (
    TaskPromptClient,
    compare_question_results,
    build_comparison_summary,
)


UNSEEN_PATH = (
    BASE_DIR
    / "evaluation"
    / "benchmarks"
    / "unseen_questions.json"
)

UNSEEN_RESULTS_DIR = (
    BASE_DIR
    / "evaluation"
    / "results"
    / "unseen"
)


def load_unseen_benchmark():

    with open(
        UNSEEN_PATH,
        encoding="utf-8"
    ) as file:

        cases = json.load(file)

    if not isinstance(cases, list) or not cases:

        raise ValueError(
            "Unseen benchmark must be a non-empty list."
        )

    development_cases = load_benchmark()

    development_ids = {
        case["id"]
        for case in development_cases
    }

    development_prompts = {
        case["prompt"].strip().lower()
        for case in development_cases
    }

    unseen_ids = [
        case["id"]
        for case in cases
    ]

    unseen_prompts = [
        case["prompt"].strip().lower()
        for case in cases
    ]

    if len(unseen_ids) != len(set(unseen_ids)):

        raise ValueError(
            "Duplicate unseen benchmark IDs."
        )

    if len(unseen_prompts) != len(set(unseen_prompts)):

        raise ValueError(
            "Duplicate unseen benchmark prompts."
        )

    if development_ids.intersection(unseen_ids):

        raise ValueError(
            "Benchmark ID overlap detected."
        )

    if development_prompts.intersection(
        unseen_prompts
    ):

        raise ValueError(
            "Benchmark prompt overlap detected."
        )

    return cases

def get_benchmark_hash():

    return hashlib.sha256(
        UNSEEN_PATH.read_bytes()
    ).hexdigest()


def run_unseen_comparison(client=None):

    if client is None:

        client = OllamaClient()

    cases = load_unseen_benchmark()

    baseline_results = []

    improved_results = []

    for index, case in enumerate(cases):

        print(
            f"\n[{index + 1}/{len(cases)}]",
            case["id"]
        )

        improved_client = TaskPromptClient(
            client=client,
            task=case["category"]
        )

        if index % 2 == 0:

            baseline = run_single_case(
                client,
                case
            )

            improved = run_single_case(
                improved_client,
                case
            )

        else:

            improved = run_single_case(
                improved_client,
                case
            )

            baseline = run_single_case(
                client,
                case
            )

        baseline["prompt_version"] = (
            "baseline_v1"
        )

        improved["prompt_version"] = (
            get_prompt_metadata(
                case["category"]
            )["prompt_version"]
        )

        baseline_results.append(baseline)

        improved_results.append(improved)

        print(
            "Baseline:",
            baseline["passed"],
            "|",
            baseline["response"]
        )

        print(
            "Improved:",
            improved["passed"],
            "|",
            improved["response"]
        )

    return baseline_results, improved_results


def save_unseen_results(
    baseline,
    improved,
    comparison,
    categories,
    summary
):

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    run_dir = UNSEEN_RESULTS_DIR / run_id

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    pd.DataFrame(baseline).to_csv(
        run_dir / "baseline_results.csv",
        index=False
    )

    pd.DataFrame(improved).to_csv(
        run_dir / "improved_results.csv",
        index=False
    )

    comparison.to_csv(
        run_dir / "question_comparison.csv",
        index=False
    )

    categories.to_csv(
        run_dir / "category_comparison.csv",
        index=False
    )

    comparison[
        comparison["passed_improved"] == False
    ].to_csv(
        run_dir / "failed_cases.csv",
        index=False
    )

    comparison[
        comparison["result_change"] == "regression"
    ].to_csv(
        run_dir / "regressions.csv",
        index=False
    )

    with open(
        run_dir / "unseen_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    (run_dir / "benchmark_snapshot.json").write_bytes(
        UNSEEN_PATH.read_bytes()
    )

    return run_dir


def main():

    print("STARTING UNSEEN BENCHMARK")

    benchmark_hash = get_benchmark_hash()

    print("Benchmark SHA-256:", benchmark_hash)

    baseline, improved = (
        run_unseen_comparison()
    )

    if get_benchmark_hash() != benchmark_hash:

        raise RuntimeError(
            "Benchmark changed during evaluation."
        )

    comparison = compare_question_results(
        baseline,
        improved
    )

    summary, categories = (
        build_comparison_summary(
            baseline,
            improved,
            comparison
        )
    )

    summary["experiment"] = (
        "unseen_prompt_generalization"
    )

    summary["benchmark_sha256"] = (
        benchmark_hash
    )

    summary["benchmark_type"] = (
        "held_out_prompt_evaluation"
    )

    summary["limitations"] = [
        "Small manually constructed benchmark.",

        "Questions cover previously defined task categories.",

        "Exact prompt overlap was checked, "
        "but semantic similarity remains possible.",

        "Keyword checks require manual semantic review.",

        "SQL execution equivalence is dataset dependent.",

        "This evaluation does not establish "
        "production-level reliability.",

        "Schema-constrained generation and retries "
        "are evaluated separately."
    ]

    run_dir = save_unseen_results(
        baseline,
        improved,
        comparison,
        categories,
        summary
    )

    print("\nUNSEEN BENCHMARK SUMMARY")

    print(json.dumps(
        summary,
        indent=4
    ))

    print("\nQUESTION COMPARISON")

    print(
        comparison[
            [
                "id",
                "passed_baseline",
                "passed_improved",
                "result_change"
            ]
        ].to_string(index=False)
    )

    print("\nCATEGORY COMPARISON")

    print(categories.to_string(index=False))

    print("\nReports saved to:", run_dir)


if __name__ == "__main__":

    main()
