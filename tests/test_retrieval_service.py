
import pytest

from backend.services.retrieval_service import (
    validate_retrieval_settings,
    filter_candidates,
)


@pytest.fixture
def candidates():

    return [
        {
            "rank": 1,
            "chunk_id": "a",
            "category": "definitions",
            "similarity_score": 0.8,
            "content": "GMV definition"
        },
        {
            "rank": 2,
            "chunk_id": "b",
            "category": "policies",
            "similarity_score": 0.6,
            "content": "Escalation policy"
        },
        {
            "rank": 3,
            "chunk_id": "c",
            "category": "methodology",
            "similarity_score": 0.2,
            "content": "Forecasting methodology"
        }
    ]


def test_similarity_threshold(candidates):

    result = filter_candidates(
        candidates,
        min_similarity=0.5
    )

    assert len(result) == 2


def test_category_filter(candidates):

    result = filter_candidates(
        candidates,
        category="policies"
    )

    assert len(result) == 1

    assert result[0]["chunk_id"] == "b"


def test_top_k(candidates):

    result = filter_candidates(
        candidates,
        top_k=1
    )

    assert len(result) == 1


def test_empty_retrieval(candidates):

    result = filter_candidates(
        candidates,
        min_similarity=0.95
    )

    assert result == []


def test_duplicate_ids(candidates):

    result = filter_candidates(
        candidates + [candidates[0]]
    )

    assert len(result) == 2


def test_duplicate_content(candidates):

    duplicate = dict(candidates[0])

    duplicate["chunk_id"] = "different"

    result = filter_candidates(
        candidates + [duplicate]
    )

    assert len(result) == 2


def test_rank_preservation(candidates):

    result = filter_candidates(
        candidates,
        category="policies"
    )

    assert result[0]["rank"] == 1

    assert result[0]["original_rank"] == 2


def test_invalid_category():

    with pytest.raises(ValueError):

        validate_retrieval_settings(
            5,
            0.3,
            "invalid"
        )


def test_invalid_threshold():

    with pytest.raises(ValueError):

        validate_retrieval_settings(
            5,
            1.5
        )


def test_invalid_top_k():

    with pytest.raises(ValueError):

        validate_retrieval_settings(
            0,
            0.3
        )


def test_nan_threshold():

    with pytest.raises(ValueError):

        validate_retrieval_settings(
            5,
            float("nan")
        )
