
import pytest

from backend.services.rag_service import (
    RAGEvidenceError,
    validate_rag_question,
    prepare_sources,
    build_rag_prompt,
    validate_rag_selection,
    render_rag_answer,
    answer_knowledge_question,
    select_rag_evidence,
)

from backend.services.llm_service import (
    LLMConnectionError,
)


@pytest.fixture
def candidates():

    return [{
        "chunk_id": "chunk1",

        "document_title": "Business KPIs",

        "section_title": "GMV",

        "source_path": "definitions/kpis.md",

        "category": "definitions",

        "similarity_score": 0.85,

        "content": (
            "GMV excludes freight charges."
        )
    }]


@pytest.fixture
def sources(candidates):

    return prepare_sources(candidates)


def test_valid_question():

    assert validate_rag_question(
        "  What is GMV?  "
    ) == "What is GMV?"


def test_empty_question():

    with pytest.raises(ValueError):

        validate_rag_question(" ")


def test_invalid_question_type():

    with pytest.raises(TypeError):

        validate_rag_question(123)


def test_long_question():

    with pytest.raises(ValueError):

        validate_rag_question("x" * 2000)


def test_prepare_sources(sources):

    assert sources[0]["source_id"] == "S1"


def test_source_metadata(sources):

    assert sources[0]["chunk_id"] == "chunk1"


def test_duplicate_sources(candidates):

    result = prepare_sources(
        candidates + candidates
    )

    assert len(result) == 1


def test_prompt_contains_question(sources):

    prompt = build_rag_prompt(
        "What is GMV?",
        sources
    )

    assert "What is GMV?" in prompt

    assert "GMV excludes freight" in prompt


def test_valid_selection(sources):

    result = validate_rag_selection(
        {
            "answerable": True,
            "source_ids": ["S1"]
        },
        sources
    )

    assert result == sources


def test_unknown_citation(sources):

    with pytest.raises(RAGEvidenceError):

        validate_rag_selection(
            {
                "answerable": True,
                "source_ids": ["S99"]
            },
            sources
        )


def test_duplicate_citations(sources):

    with pytest.raises(RAGEvidenceError):

        validate_rag_selection(
            {
                "answerable": True,
                "source_ids": ["S1", "S1"]
            },
            sources
        )


def test_answerable_without_evidence(sources):

    with pytest.raises(RAGEvidenceError):

        validate_rag_selection(
            {
                "answerable": True,
                "source_ids": []
            },
            sources
        )


def test_unanswerable_with_sources(sources):

    with pytest.raises(RAGEvidenceError):

        validate_rag_selection(
            {
                "answerable": False,
                "source_ids": ["S1"]
            },
            sources
        )


def test_valid_abstention(sources):

    result = validate_rag_selection(
        {
            "answerable": False,
            "source_ids": []
        },
        sources
    )

    assert result == []


def test_grounded_rendering(sources):

    answer = render_rag_answer(
        sources,
        True
    )

    assert "GMV excludes freight charges." in answer

    assert "[S1]" in answer

    assert "definitions/kpis.md" in answer


def test_insufficient_rendering():

    answer = render_rag_answer(
        [],
        False
    )

    assert "sufficient evidence" in answer


def test_no_retrieval_skips_llm(monkeypatch):

    monkeypatch.setattr(
        "backend.services.rag_service."
        "retrieve_documents",

        lambda **kwargs: {
            "results": []
        }
    )

    def unexpected_llm_call(*args, **kwargs):

        pytest.fail(
            "LLM should not be called."
        )

    monkeypatch.setattr(
        "backend.services.rag_service."
        "generate_structured",

        unexpected_llm_call
    )

    result = answer_knowledge_question(
        "Unsupported question"
    )

    assert result["answerable"] is False

    assert result["attempt_count"] == 0

    assert result["citation_count"] == 0


def test_successful_pipeline(
    candidates,
    monkeypatch
):

    monkeypatch.setattr(
        "backend.services.rag_service."
        "retrieve_documents",

        lambda **kwargs: {
            "results": candidates
        }
    )

    monkeypatch.setattr(
        "backend.services.rag_service."
        "generate_structured",

        lambda **kwargs: {
            "data": {
                "answerable": True,
                "source_ids": ["S1"]
            },

            "model": "mock-model",

            "metrics": {}
        }
    )

    result = answer_knowledge_question(
        "What is GMV?"
    )

    assert result["answerable"] is True

    assert result["citation_count"] == 1

    assert "[S1]" in result["answer"]


def test_retry_invalid_citation(
    sources,
    monkeypatch
):

    responses = iter([
        {
            "answerable": True,
            "source_ids": ["S99"]
        },
        {
            "answerable": True,
            "source_ids": ["S1"]
        }
    ])

    monkeypatch.setattr(
        "backend.services.rag_service."
        "generate_structured",

        lambda **kwargs: {
            "data": next(responses),

            "model": "mock-model",

            "metrics": {}
        }
    )

    result = select_rag_evidence(
        "What is GMV?",
        sources
    )

    assert result["answerable"] is True

    assert len(result["attempts"]) == 2


def test_llm_unavailable(
    sources,
    monkeypatch
):

    def unavailable(**kwargs):

        raise LLMConnectionError(
            "Ollama unavailable"
        )

    monkeypatch.setattr(
        "backend.services.rag_service."
        "generate_structured",

        unavailable
    )

    result = select_rag_evidence(
        "What is GMV?",
        sources
    )

    assert result["answerable"] is False

    assert result["selected_sources"] == []

    assert result["selection_method"] == (
        "safe_abstention"
    )
