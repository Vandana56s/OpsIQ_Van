import json

from datetime import datetime, timezone

import pandas as pd

from config.settings import BASE_DIR

from backend.services.llm_service import (
    OllamaClient,
)

from backend.services.prompt_service import (
    get_system_prompt,
    get_prompt_metadata,
)

from evaluation.runner import (
    load_benchmark,
    run_single_case,
    summarize_results,
)


COMPARISON_DIR = (
    BASE_DIR
    / "evaluation"
    / "results"
    / "prompt_comparison"
)

COMPARISON_DIR.mkdir(
    parents=True,
    exist_ok=True
)

class TaskPromptClient:

    def __init__(self, client, task):

        self.client = client

        self.task = task

        self.model = client.model

    def generate(self, **kwargs):

        kwargs["system_prompt"] = (
            get_system_prompt(self.task)
        )

        return self.client.generate(
            **kwargs
        )


def run_prompt_comparison(client=None):

    if client is None:

        client = OllamaClient()

    cases = load_benchmark()

    baseline_results = []

    improved_results = []

    for index, case in enumerate(cases):

        print("\n" + "=" * 60)

        print(
            f"[{index + 1}/{len(cases)}]",
            case["id"],
            case["category"]
        )

        improved_client = TaskPromptClient(
            client=client,
            task=case["category"]
        )

        # Alternate execution order to reduce
        # systematic warm-model advantage.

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

        baseline["prompt_version"] = "baseline_v1"

        improved["prompt_version"] = (
            get_prompt_metadata(
                case["category"]
            )["prompt_version"]
        )

        baseline_results.append(baseline)

        improved_results.append(improved)

        print("\nBASELINE")

        print("Response:", baseline["response"])

        print("Passed:", baseline["passed"])

        print("\nIMPROVED")

        print("Response:", improved["response"])

        print("Passed:", improved["passed"])

    return baseline_results, improved_results

def classify_result_change(
    baseline_passed,
    improved_passed
):

    if baseline_passed and improved_passed:

        return "stable_pass"

    if not baseline_passed and improved_passed:

        return "improvement"

    if baseline_passed and not improved_passed:

        return "regression"

    return "persistent_failure"


def compare_question_results(
    baseline_results,
    improved_results
):

    baseline = pd.DataFrame(
        baseline_results
    )

    improved = pd.DataFrame(
        improved_results
    )

    comparison = baseline.merge(
        improved,
        on=["id", "category"],
        suffixes=("_baseline", "_improved"),
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not comparison["_merge"].eq("both").all():

        raise ValueError(
            "Benchmark question IDs do not match."
        )

    comparison = comparison.drop(
        columns="_merge"
    )

    comparison["result_change"] = (
        comparison.apply(
            lambda row: classify_result_change(
                row["passed_baseline"],
                row["passed_improved"]
            ),
            axis=1
        )
    )

    comparison["latency_change_ms"] = (
        comparison["execution_time_ms_improved"]
        - comparison["execution_time_ms_baseline"]
    )

    return comparison


def build_comparison_summary(
    baseline_results,
    improved_results,
    comparison
):

    baseline_summary, baseline_categories = (
        summarize_results(baseline_results)
    )

    improved_summary, improved_categories = (
        summarize_results(improved_results)
    )

    baseline_rate = baseline_summary[
        "automated_pass_rate_pct"
    ]

    improved_rate = improved_summary[
        "automated_pass_rate_pct"
    ]

    baseline_latency = baseline_summary[
        "average_latency_ms"
    ]

    improved_latency = improved_summary[
        "average_latency_ms"
    ]

    latency_change = None

    if (
        baseline_latency is not None
        and improved_latency is not None
        and baseline_latency > 0
    ):

        latency_change = round(
            (
                improved_latency
                - baseline_latency
            )
            / baseline_latency * 100,
            2
        )

    change_counts = comparison[
        "result_change"
    ].value_counts()

    summary = {
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "experiment": (
            "baseline_vs_task_specific_prompts"
        ),

        "model": baseline_summary["model"],

        "total_questions": len(comparison),

        "baseline": baseline_summary,

        "improved": improved_summary,

        "pass_rate_change_pp": round(
            improved_rate - baseline_rate,
            2
        ),

        "latency_change_pct": latency_change,

        "stable_passes": int(
            change_counts.get("stable_pass", 0)
        ),

        "improvements": int(
            change_counts.get("improvement", 0)
        ),

        "regressions": int(
            change_counts.get("regression", 0)
        ),

        "persistent_failures": int(
            change_counts.get(
                "persistent_failure", 0
            )
        ),

        "limitations": [
            "Small development benchmark.",

            "Prompts were designed after reviewing "
            "the original benchmark.",

            "Improvement does not establish "
            "generalization to unseen questions.",

            "Single-run latency measurements "
            "are hardware dependent.",

            "Inference errors count as failed "
            "cases in the existing evaluator.",

            "Structured schema enforcement and "
            "retries are evaluated separately."
        ]
    }

    category_comparison = (
        baseline_categories.merge(
            improved_categories,
            on="category",
            suffixes=("_baseline", "_improved"),
            validate="one_to_one"
        )
    )

    category_comparison[
        "pass_rate_change_pp"
    ] = (
        category_comparison[
            "pass_rate_pct_improved"
        ]
        - category_comparison[
            "pass_rate_pct_baseline"
        ]
    ).round(2)

    return summary, category_comparison


def save_comparison_results(
    baseline_results,
    improved_results,
    comparison,
    summary,
    category_comparison
):

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    run_dir = COMPARISON_DIR / run_id

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    pd.DataFrame(
        baseline_results
    ).to_csv(
        run_dir / "baseline_results.csv",
        index=False
    )

    pd.DataFrame(
        improved_results
    ).to_csv(
        run_dir / "improved_results.csv",
        index=False
    )

    comparison.to_csv(
        run_dir / "question_comparison.csv",
        index=False
    )

    category_comparison.to_csv(
        run_dir / "category_comparison.csv",
        index=False
    )

    comparison[
        comparison["result_change"] == "regression"
    ].to_csv(
        run_dir / "regressions.csv",
        index=False
    )

    with open(
        run_dir / "comparison_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    return run_dir


def main():

    print("STARTING PROMPT COMPARISON")

    baseline, improved = (
        run_prompt_comparison()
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

    run_dir = save_comparison_results(
        baseline,
        improved,
        comparison,
        summary,
        categories
    )

    print("\n" + "=" * 60)

    print("COMPARATIVE SUMMARY")

    print(json.dumps(
        summary,
        indent=4
    ))

    print("\nQUESTION LEVEL RESULTS")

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

    print(
        categories[
            [
                "category",
                "pass_rate_pct_baseline",
                "pass_rate_pct_improved",
                "pass_rate_change_pp"
            ]
        ].to_string(index=False)
    )

    print("\nReports saved to:")

    print(run_dir)


if __name__ == "__main__":

    main()
