
import pytest

from backend.services.document_service import (
    load_document,
    load_documents,
)

from backend.services.chunking_service import (
    validate_chunk_settings,
    split_markdown_sections,
    split_text_with_overlap,
    chunk_document,
    chunk_documents,
    summarize_chunks,
)


@pytest.fixture
def document(tmp_path):

    path = tmp_path / "business.md"

    path.write_text(
        "# Business KPIs\n\n"
        "## GMV\n\n"
        "GMV measures merchandise value.\n\n"
        "## Cancellation Rate\n\n"
        "Cancellation rate measures "
        "cancelled orders.",
        encoding="utf-8"
    )

    return load_document(
        path,
        root=tmp_path
    )


def test_valid_settings():

    validate_chunk_settings(120, 20)


def test_invalid_chunk_size():

    with pytest.raises(ValueError):

        validate_chunk_settings(0, 0)


def test_invalid_overlap():

    with pytest.raises(ValueError):

        validate_chunk_settings(20, 20)


def test_negative_overlap():

    with pytest.raises(ValueError):

        validate_chunk_settings(120, -1)


def test_invalid_setting_type():

    with pytest.raises(TypeError):

        validate_chunk_settings(120.5, 20)


def test_section_extraction(document):

    sections = split_markdown_sections(
        document.content,
        document.title
    )

    assert len(sections) == 2

    assert sections[0]["section_title"] == "GMV"

    assert sections[1]["section_title"] == (
        "Cancellation Rate"
    )


def test_plain_text_section():

    sections = split_markdown_sections(
        "Plain text content.",
        "Example"
    )

    assert sections == [{
        "section_title": "Example",
        "content": "Plain text content."
    }]


def test_code_block_heading():

    sections = split_markdown_sections(
        "## Example\n"
        "```\n"
        "# Not a section\n"
        "```\n",
        "Document"
    )

    assert len(sections) == 1

    assert "# Not a section" in (
        sections[0]["content"]
    )


def test_short_text():

    chunks = split_text_with_overlap(
        "one two three",
        max_words=5,
        overlap_words=1
    )

    assert chunks == ["one two three"]


def test_empty_text():

    assert split_text_with_overlap(" ") == []


def test_overlapping_chunks():

    chunks = split_text_with_overlap(
        "A B C D E F G H I J",
        max_words=5,
        overlap_words=2
    )

    assert chunks == [
        "A B C D E",
        "D E F G H",
        "G H I J"
    ]


def test_word_limit():

    chunks = split_text_with_overlap(
        " ".join(["word"] * 350),
        max_words=120,
        overlap_words=20
    )

    assert all(
        len(chunk.split()) <= 120
        for chunk in chunks
    )


def test_formatting_preserved():

    chunks = split_text_with_overlap(
        "First paragraph.\n\nSecond paragraph.",
        max_words=10,
        overlap_words=2
    )

    assert "\n\n" in chunks[0]


def test_chunk_document(document):

    chunks = chunk_document(document)

    assert len(chunks) == 2

    assert chunks[0].document_id == (
        document.document_id
    )


def test_chunk_metadata(document):

    chunk = chunk_document(document)[0]

    assert chunk.source_path == (
        document.source_path
    )

    assert chunk.document_hash == (
        document.content_hash
    )


def test_embedding_context(document):

    chunk = chunk_document(document)[0]

    assert document.title in (
        chunk.embedding_text
    )

    assert chunk.section_title in (
        chunk.embedding_text
    )

    assert chunk.content in (
        chunk.embedding_text
    )


def test_stable_chunk_ids(document):

    first = chunk_document(document)

    second = chunk_document(document)

    assert [
        c.chunk_id for c in first
    ] == [
        c.chunk_id for c in second
    ]


def test_configuration_changes_id(document):

    first = chunk_document(
        document,
        max_words=120,
        overlap_words=20
    )

    second = chunk_document(
        document,
        max_words=100,
        overlap_words=10
    )

    assert first[0].chunk_id != (
        second[0].chunk_id
    )


def test_duplicate_documents(document):

    with pytest.raises(ValueError):

        chunk_documents([
            document,
            document
        ])


def test_empty_documents():

    with pytest.raises(ValueError):

        chunk_documents([])


def test_chunk_summary(document):

    chunks = chunk_document(document)

    summary = summarize_chunks(chunks)

    assert summary["total_chunks"] == 2

    assert summary["total_documents"] == 1


def test_actual_knowledge_base():

    documents = load_documents()

    chunks = chunk_documents(documents)

    assert len(chunks) >= len(documents)

    assert len({
        chunk.document_id
        for chunk in chunks
    }) == len(documents)

    assert len({
        chunk.chunk_id
        for chunk in chunks
    }) == len(chunks)
