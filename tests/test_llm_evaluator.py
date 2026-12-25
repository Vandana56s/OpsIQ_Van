
import pytest

from evaluation.metrics import (
    evaluate_exact,
    evaluate_contains_all,
    evaluate_json,
    extract_sql,
    validate_benchmark_sql,
    evaluate_sql,
    evaluate_response,
)

from evaluation.runner import (
    load_benchmark,
    run_single_case,
    summarize_results,
)

from backend.services.llm_service import (
    LLMServiceError,
)


def test_exact_match():
    assert evaluate_exact("5%", "5%")


def test_exact_match_whitespace():
    assert evaluate_exact("  5%  ", "5%")


def test_exact_match_failure():
    assert not evaluate_exact("10%", "5%")


def test_exact_match_format_violation():
    assert not evaluate_exact(
        "The answer is 5%",
        "5%"
    )


def test_contains_all():
    assert evaluate_contains_all(
        "Orders fell 40% and GMV fell 30%",
        ["40", "30"]
    )


def test_contains_all_failure():
    assert not evaluate_contains_all(
        "Orders fell 40%",
        ["40", "30"]
    )


def test_valid_json():
    assert evaluate_json(
        '{"metric": "gmv"}',
        {"metric": "gmv"}
    )


def test_invalid_json():
    assert not evaluate_json(
        "Invalid JSON",
        {"metric": "gmv"}
    )


def test_extra_json_keys():
    assert not evaluate_json(
        '{"metric": "gmv", "extra": 1}',
        {"metric": "gmv"}
    )


def test_json_type_validation():
    assert not evaluate_json(
        '{"orders": true}',
        {"orders": 1}
    )


def test_json_non_object():
    assert not evaluate_json(
        '["gmv"]',
        {"metric": "gmv"}
    )


def test_extract_sql():
    assert extract_sql(
        "```sql\nSELECT COUNT(*) FROM orders;\n```"
    ) == "SELECT COUNT(*) FROM orders;"


def test_valid_benchmark_sql():
    assert validate_benchmark_sql(
        "SELECT COUNT(*) "
        "FROM analytics.order_summary"
    )


def test_valid_filtered_sql():
    assert validate_benchmark_sql(
        "SELECT COUNT(*) "
        "FROM analytics.order_summary "
        "WHERE order_status = 'canceled'"
    )


def test_reject_delete():
    assert not validate_benchmark_sql(
        "DELETE FROM analytics.order_summary"
    )


def test_reject_multiple_statements():
    assert not validate_benchmark_sql(
        "SELECT COUNT(*) "
        "FROM analytics.order_summary;"
        "DROP TABLE raw.orders;"
    )


def test_reject_unapproved_table():
    assert not validate_benchmark_sql(
        "SELECT COUNT(*) FROM raw.orders"
    )


def test_reject_external_access():
    assert not validate_benchmark_sql(
        "SELECT * FROM read_csv_auto('/tmp/data.csv')"
    )


def test_reject_union():
    assert not validate_benchmark_sql(
        "SELECT COUNT(*) "
        "FROM analytics.order_summary "
        "UNION ALL SELECT 1"
    )


def test_reject_non_aggregate_query():
    assert not validate_benchmark_sql(
        "SELECT * FROM analytics.order_summary"
    )


def test_reject_unapproved_column():
    assert not validate_benchmark_sql(
        "SELECT COUNT(customer_id) "
        "FROM analytics.order_summary"
    )


def test_sql_execution():
    assert evaluate_sql(
        "SELECT COUNT(order_id) "
        "FROM analytics.order_summary",
        "SELECT COUNT(*) "
        "FROM analytics.order_summary"
    )


def test_sql_execution_wrong_result():
    assert not evaluate_sql(
        "SELECT COUNT(*) "
        "FROM analytics.order_summary",
        "SELECT COUNT(*) "
        "FROM analytics.order_summary "
        "WHERE order_status = 'canceled'"
    )


def test_benchmark_dataset():

    cases = load_benchmark()

    assert len(cases) == 12

    assert len({
        case["id"] for case in cases
    }) == 12

    assert len({
        case["category"] for case in cases
    }) == 6


def test_unknown_evaluation_type():

    with pytest.raises(ValueError):

        evaluate_response(
            {"evaluation_type": "unknown"},
            "response"
        )


def test_empty_summary():

    with pytest.raises(ValueError):

        summarize_results([])


def test_summary():

    results = [
        {
            "id": "A",
            "category": "numerical_reasoning",
            "model": "test-model",
            "passed": True,
            "manual_review_required": False,
            "error": None,
            "execution_time_ms": 1000,
            "tokens_per_second": 20
        },
        {
            "id": "B",
            "category": "numerical_reasoning",
            "model": "test-model",
            "passed": False,
            "manual_review_required": False,
            "error": None,
            "execution_time_ms": 2000,
            "tokens_per_second": 30
        }
    ]

    summary, categories = summarize_results(
        results
    )

    assert summary["total_cases"] == 2

    assert summary["passed_cases"] == 1

    assert summary["failed_cases"] == 1

    assert summary["automated_pass_rate_pct"] == 50

    assert summary["average_latency_ms"] == 1500

    assert summary["median_latency_ms"] == 1500

    assert summary["p95_latency_ms"] == 1950

    assert summary["average_tokens_per_second"] == 25

    assert len(categories) == 1


class MockLLMClient:

    model = "test-model"

    def __init__(
        self,
        content="5%",
        done_reason="stop",
        fail=False
    ):

        self.content = content

        self.done_reason = done_reason

        self.fail = fail

    def generate(self, **kwargs):

        if self.fail:

            raise LLMServiceError(
                "Simulated inference failure"
            )

        return {
            "model": self.model,
            "content": self.content,
            "done_reason": self.done_reason,
            "metrics": {
                "execution_time_ms": 500,
                "prompt_tokens": 40,
                "completion_tokens": 5,
                "tokens_per_second": 25
            }
        }


def create_sample_case():

    return {
        "id": "TEST_001",
        "category": "numerical_reasoning",
        "prompt": "Return 5%",
        "evaluation_type": "exact",
        "expected": "5%"
    }


def test_successful_benchmark_case():

    client = MockLLMClient(
        content="5%"
    )

    record = run_single_case(
        client,
        create_sample_case()
    )

    assert record["passed"] is True

    assert record["error"] is None

    assert record["execution_time_ms"] == 500


def test_incorrect_benchmark_case():

    client = MockLLMClient(
        content="10%"
    )

    record = run_single_case(
        client,
        create_sample_case()
    )

    assert record["passed"] is False

    assert record["error"] is None


def test_truncated_benchmark_case():

    client = MockLLMClient(
        content="5%",
        done_reason="length"
    )

    record = run_single_case(
        client,
        create_sample_case()
    )

    assert record["passed"] is False

    assert record["error"] is not None


def test_inference_failure():

    client = MockLLMClient(
        fail=True
    )

    record = run_single_case(
        client,
        create_sample_case()
    )

    assert record["passed"] is False

    assert record["response"] is None

    assert record["error"] == (
        "Simulated inference failure"
    )
