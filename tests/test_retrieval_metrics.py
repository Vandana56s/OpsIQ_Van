
import pytest

from evaluation.retrieval_metrics import (
    evaluate_ranking,
)


def test_perfect_retrieval():

    result = evaluate_ranking(
        ["a", "b"],
        {"a", "b"},
        2
    )

    assert result["precision_at_k"] == 1

    assert result["recall_at_k"] == 1

    assert result["ndcg_at_k"] == pytest.approx(1)


def test_no_relevant_results():

    result = evaluate_ranking(
        ["x", "y"],
        {"a", "b"},
        2
    )

    assert result["hit_rate"] == 0

    assert result["reciprocal_rank"] == 0


def test_partial_retrieval():

    result = evaluate_ranking(
        ["a", "x", "b"],
        {"a", "b", "c"},
        3
    )

    assert result["precision_at_k"] == (
        pytest.approx(2 / 3)
    )

    assert result["recall_at_k"] == (
        pytest.approx(2 / 3)
    )


def test_reciprocal_rank():

    result = evaluate_ranking(
        ["x", "a", "b"],
        {"a", "b"},
        3
    )

    assert result["reciprocal_rank"] == 0.5


def test_duplicate_retrieval():

    result = evaluate_ranking(
        ["a", "a"],
        {"a"},
        2
    )

    assert result["relevant_retrieved"] == 1


def test_empty_retrieval():

    result = evaluate_ranking(
        [],
        {"a"},
        5
    )

    assert result["recall_at_k"] == 0


def test_invalid_k():

    with pytest.raises(ValueError):

        evaluate_ranking(
            ["a"],
            {"a"},
            0
        )


def test_missing_relevance_labels():

    with pytest.raises(ValueError):

        evaluate_ranking(
            ["a"],
            set(),
            1
        )


def test_ranking_quality():

    first = evaluate_ranking(
        ["a", "x"],
        {"a"},
        2
    )

    second = evaluate_ranking(
        ["x", "a"],
        {"a"},
        2
    )

    assert first["ndcg_at_k"] > (
        second["ndcg_at_k"]
    )
