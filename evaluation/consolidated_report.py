import json
import subprocess
import sys

from pathlib import Path
from datetime import datetime, timezone

from config.settings import BASE_DIR


RESULTS_DIR = (
    BASE_DIR / "evaluation" / "results"
)

REPORT_DIR = (
    BASE_DIR / "artifacts" / "reports" / "llm"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def find_latest_report(directory, filename):

    directory = Path(directory)

    candidates = sorted(
        directory.glob(f"*/{filename}"),
        reverse=True
    )

    if not candidates:
        return None

    return candidates[0]


def load_report(path):

    if path is None or not path.exists():
        return None

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def collect_evaluation_reports():

    paths = {
        "original_baseline": (
            RESULTS_DIR
            / "baseline_v1"
            / "llm_benchmark_summary.json"
        ),

        "prompt_comparison": find_latest_report(
            RESULTS_DIR / "prompt_comparison",
            "comparison_summary.json"
        ),

        "unseen_evaluation": find_latest_report(
            RESULTS_DIR / "unseen",
            "unseen_summary.json"
        ),

        "grounded_evaluation": find_latest_report(
            RESULTS_DIR / "grounded",
            "grounded_summary.json"
        )
    }

    reports = {}

    for name, path in paths.items():

        data = load_report(path)

        reports[name] = {
            "available": data is not None,

            "source": (
                str(path.relative_to(BASE_DIR))
                if path is not None
                else None
            ),

            "data": data
        }

    return reports


def find_latest_report(directory, filename):

    directory = Path(directory)

    candidates = sorted(
        directory.glob(f"*/{filename}"),
        reverse=True
    )

    if not candidates:
        return None

    return candidates[0]


def load_report(path):

    if path is None or not path.exists():
        return None

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def collect_evaluation_reports():

    paths = {
        "original_baseline": (
            RESULTS_DIR
            / "baseline_v1"
            / "llm_benchmark_summary.json"
        ),

        "prompt_comparison": find_latest_report(
            RESULTS_DIR / "prompt_comparison",
            "comparison_summary.json"
        ),

        "unseen_evaluation": find_latest_report(
            RESULTS_DIR / "unseen",
            "unseen_summary.json"
        ),

        "grounded_evaluation": find_latest_report(
            RESULTS_DIR / "grounded",
            "grounded_summary.json"
        )
    }

    reports = {}

    for name, path in paths.items():

        data = load_report(path)

        reports[name] = {
            "available": data is not None,

            "source": (
                str(path.relative_to(BASE_DIR))
                if path is not None
                else None
            ),

            "data": data
        }

    return reports


def run_test_suite():

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "-q"
        ],

        cwd=BASE_DIR,

        capture_output=True,

        text=True
    )

    output = (
        result.stdout
        + "\n"
        + result.stderr
    ).strip()

    return {
        "passed": result.returncode == 0,

        "exit_code": result.returncode,

        "summary": (
            output.splitlines()[-1]
            if output else "No test output"
        ),

        "output": output
    }


def build_consolidated_report(
    reports,
    test_results
):

    missing_reports = [
        name
        for name, report in reports.items()
        if not report["available"]
    ]

    return {
        "project": "OpsIQ",

        "phase": "LLM engineering and reliability",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "model": "qwen2.5:3b",

        "inference_provider": "Ollama",

        "evaluation_reports": reports,

        "automated_tests": test_results,

        "missing_reports": missing_reports,

        "all_reports_available": (
            len(missing_reports) == 0
        ),

        "engineering_decisions": [
            "Use deterministic Python and SQL "
            "for numerical calculations.",

            "Use the LLM for interpretation "
            "and evidence selection.",

            "Validate structured outputs "
            "using Pydantic.",

            "Reject unknown evidence references.",

            "Limit inference to two attempts.",

            "Use deterministic fallbacks "
            "when inference fails.",

            "Distinguish historical observations "
            "from forecasts and recommendations."
        ],

        "limitations": [
            "Small manually constructed benchmarks.",

            "Exact-match evaluation can reject "
            "mathematically equivalent answers.",

            "LLMs can make arithmetic errors.",

            "Evidence integrity does not independently "
            "establish analytical correctness.",

            "Keyword-based intent rules have "
            "limited generalization.",

            "Historical demonstration dataset.",

            "Production-level reliability has "
            "not been established."
        ]
    }


def format_value(value, suffix=""):

    if value is None:
        return "Unavailable"

    return f"{value}{suffix}"


def generate_markdown(report):

    lines = [
        "# OpsIQ — LLM Evaluation Report",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "## Model Configuration",
        "",
        f"- Model: {report['model']}",
        "- Inference: Ollama",
        "- Deployment: Local",
        "",
        "## Automated Tests",
        "",
        f"- Passed: {report['automated_tests']['passed']}",
        f"- Summary: {report['automated_tests']['summary']}",
        ""
    ]

    reports = report["evaluation_reports"]

    baseline = reports["original_baseline"]["data"]

    if baseline:

        lines.extend([
            "## Original Baseline",
            "",
            "- Pass rate: " + format_value(
                baseline.get("automated_pass_rate_pct"),
                "%"
            ),
            "- Average latency: " + format_value(
                baseline.get("average_latency_ms"),
                " ms"
            ),
            ""
        ])

    for key, heading in [
        ("prompt_comparison", "Development Benchmark"),
        ("unseen_evaluation", "Unseen Benchmark")
    ]:

        data = reports[key]["data"]

        lines.extend([
            f"## {heading}",
            ""
        ])

        if not data:

            lines.extend([
                "Report unavailable.",
                ""
            ])

            continue

        baseline_rate = data["baseline"].get(
            "automated_pass_rate_pct"
        )

        improved_rate = data["improved"].get(
            "automated_pass_rate_pct"
        )

        lines.extend([
            "| Metric | Value |",
            "|---|---|",
            f"| Baseline pass rate | {format_value(baseline_rate, '%')} |",
            f"| Improved pass rate | {format_value(improved_rate, '%')} |",
            f"| Change | {format_value(data.get('pass_rate_change_pp'), ' pp')} |",
            f"| Improvements | {data.get('improvements')} |",
            f"| Regressions | {data.get('regressions')} |",
            ""
        ])

    grounded = reports["grounded_evaluation"]["data"]

    lines.extend([
        "## Grounded Response Reliability",
        ""
    ])

    if grounded:

        normal = grounded["normal_operation"]

        offline = grounded["simulated_outage"]

        lines.extend([
            "| Metric | Normal | Simulated outage |",
            "|---|---|---|"
        ])

        metrics = [
            "pass_rate_pct",
            "mean_evidence_coverage_pct",
            "evidence_integrity_pct",
            "unsupported_rejection_pct",
            "supported_fallback_rate_pct",
            "average_latency_ms",
            "error_cases"
        ]

        for metric in metrics:

            lines.append(
                f"| {metric} | "
                f"{format_value(normal.get(metric))} | "
                f"{format_value(offline.get(metric))} |"
            )

    else:

        lines.append("Report unavailable.")

    lines.extend([
        "",
        "## Engineering Decisions",
        ""
    ])

    lines.extend(
        f"- {decision}"
        for decision in report["engineering_decisions"]
    )

    lines.extend([
        "",
        "## Limitations",
        ""
    ])

    lines.extend(
        f"- {limitation}"
        for limitation in report["limitations"]
    )

    lines.extend([
        "",
        "## Missing Reports",
        ""
    ])

    if report["missing_reports"]:

        lines.extend(
            f"- {name}"
            for name in report["missing_reports"]
        )

    else:

        lines.append("None.")

    return "\n".join(lines)


def main():

    print("Collecting evaluation reports...")

    reports = collect_evaluation_reports()

    print("Running automated test suite...")

    test_results = run_test_suite()

    report = build_consolidated_report(
        reports,
        test_results
    )

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    run_dir = REPORT_DIR / run_id

    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    json_path = (
        run_dir / "llm_evaluation_report.json"
    )

    markdown_path = (
        run_dir / "llm_evaluation_report.md"
    )

    test_path = (
        run_dir / "pytest_results.txt"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    markdown_path.write_text(
        generate_markdown(report),
        encoding="utf-8"
    )

    test_path.write_text(
        test_results["output"],
        encoding="utf-8"
    )

    print("\nEVALUATION REPORT STATUS")

    for name, item in reports.items():

        print(
            name,
            "AVAILABLE"
            if item["available"]
            else "MISSING"
        )

    print("\nAutomated tests:")

    print(test_results["summary"])

    print("\nReports saved to:")

    print(run_dir)

    if not test_results["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":

    main()


