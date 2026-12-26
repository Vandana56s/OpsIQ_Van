
from backend.services.rag_review_service import (
    review_sources,
)

from backend.services.llm_service import (
    LLMConnectionError,
)


def test_review_recovers_evidence(monkeypatch):

    sources = [
        {"source_id": "S1"}
    ]

    monkeypatch.setattr(
        "backend.services.rag_review_service."
        "review_single_source",

        lambda *args, **kwargs: {
            "source_id": "S1",
            "supports_answer": True
        }
    )

    result = review_sources(
        "Question",
        sources
    )

    assert result["answerable"] is True

    assert result["selected_sources"] == sources


def test_review_rejects_irrelevant_source(
    monkeypatch
):

    monkeypatch.setattr(
        "backend.services.rag_review_service."
        "review_single_source",

        lambda *args, **kwargs: {
            "source_id": "S1",
            "supports_answer": False
        }
    )

    result = review_sources(
        "Question",
        [{"source_id": "S1"}]
    )

    assert result["answerable"] is False

    assert result["selected_sources"] == []


def test_review_stops_after_success(
    monkeypatch
):

    monkeypatch.setattr(
        "backend.services.rag_review_service."
        "review_single_source",

        lambda *args, **kwargs: {
            "supports_answer": True
        }
    )

    result = review_sources(
        "Question",
        [
            {"source_id": "S1"},
            {"source_id": "S2"}
        ]
    )

    assert result["review_count"] == 1


def test_review_empty_sources():

    result = review_sources(
        "Question",
        []
    )

    assert result["answerable"] is False

    assert result["review_count"] == 0


def test_review_connection_failure(
    monkeypatch
):

    def unavailable(*args, **kwargs):

        raise LLMConnectionError(
            "Model unavailable"
        )

    monkeypatch.setattr(
        "backend.services.rag_review_service."
        "review_single_source",

        unavailable
    )

    result = review_sources(
        "Question",
        [{"source_id": "S1"}]
    )

    assert result["answerable"] is False

    assert result["error"] is not None


def test_review_limit(monkeypatch):

    monkeypatch.setattr(
        "backend.services.rag_review_service."
        "review_single_source",

        lambda *args, **kwargs: {
            "supports_answer": False
        }
    )

    sources = [
        {"source_id": f"S{i}"}
        for i in range(10)
    ]

    result = review_sources(
        "Question",
        sources
    )

    assert result["review_count"] == 5
