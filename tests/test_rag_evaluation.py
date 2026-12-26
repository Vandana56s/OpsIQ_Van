
import pytest

from evaluation.rag_evaluation import (
    evaluate_response,
    verify_citation_integrity,
    metric_percentage,
    summarize_results,
)

import pandas as pd


@pytest.fixture
def supported_case():

    return {
        "expected_answerable": True,

        "relevant_sections": [
            ["definitions/kpis.md", "GMV"]
        ]
    }


@pytest.fixture
def valid_result():

    source = {
        "source_id": "S1",

        "chunk_id": "chunk1",

        "document_title": "KPIs",

        "section_title": "GMV",

        "source_path": "definitions/kpis.md",

        "category": "definitions",

        "content": "GMV excludes freight."
    }

    return {
        "status": "success",

        "answerable": True,

        "citation_count": 1,

        "answer": (
            "GMV excludes freight. [S1] "
            "definitions/kpis.md"
        ),

        "citations": [dict(source)],

        "retrieval": {
            "results": [dict(source)]
        }
    }


def test_valid_citation(valid_result):

    assert verify_citation_integrity(
        valid_result
    )


def test_fabricated_chunk(valid_result):

    valid_result["citations"][0][
        "chunk_id"
    ] = "unknown"

    assert not verify_citation_integrity(
        valid_result
    )


def test_modified_content(valid_result):

    valid_result["citations"][0][
        "content"
    ] = "Invented information."

    assert not verify_citation_integrity(
        valid_result
    )


def test_missing_citation_marker(valid_result):

    valid_result["answer"] = (
        "GMV excludes freight."
    )

    assert not verify_citation_integrity(
        valid_result
    )


def test_duplicate_citations(valid_result):

    valid_result["citations"].append(
        dict(valid_result["citations"][0])
    )

    valid_result["citation_count"] = 2

    assert not verify_citation_integrity(
        valid_result
    )


def test_citation_count_mismatch(valid_result):

    valid_result["citation_count"] = 5

    assert not verify_citation_integrity(
        valid_result
    )


def test_correct_answer(
    supported_case,
    valid_result
):

    result = evaluate_response(
        supported_case,
        valid_result
    )

    assert result["passed"]

    assert result["evidence_recall"] == 1.0


def test_wrong_evidence(
    supported_case,
    valid_result
):

    supported_case["relevant_sections"] = [
        ["policies/policy.md", "Escalation"]
    ]

    result = evaluate_response(
        supported_case,
        valid_result
    )

    assert not result["passed"]

    assert result["evidence_recall"] == 0.0


def test_unsupported_abstention():

    case = {
        "expected_answerable": False,
        "relevant_sections": []
    }

    result = {
        "status": "success",
        "answerable": False,
        "citation_count": 0,
        "answer": "Insufficient evidence.",
        "citations": [],
        "retrieval": {"results": []}
    }

    evaluation = evaluate_response(
        case,
        result
    )

    assert evaluation["passed"]


def test_unsupported_answer(valid_result):

    case = {
        "expected_answerable": False,
        "relevant_sections": []
    }

    evaluation = evaluate_response(
        case,
        valid_result
    )

    assert not evaluation["passed"]


def test_missing_metrics_count_as_failure():

    df = pd.DataFrame({
        "passed": [True, None, False]
    })

    assert metric_percentage(
        df,
        "passed"
    ) == pytest.approx(33.33)


def test_empty_metric():

    assert metric_percentage(
        pd.DataFrame(),
        "passed"
    ) is None


def test_degraded_response_fails(
    supported_case,
    valid_result
):

    valid_result["status"] = "degraded"

    result = evaluate_response(
        supported_case,
        valid_result
    )

    assert not result["passed"]


def test_summary_counts_execution_errors():

    df = pd.DataFrame([
        {
            "expected_answerable": True,
            "category": "definitions",
            "passed": True,
            "status": "success",
            "citation_count": 1,
            "latency_ms": 100
        },
        {
            "expected_answerable": False,
            "category": "unsupported",
            "passed": False,
            "status": "error",
            "latency_ms": 200
        }
    ])

    summary = summarize_results(df)

    assert summary["pass_rate_pct"] == 50

    assert summary["error_count"] == 1

    assert summary[
        "unsupported_rejection_pct"
    ] == 0
