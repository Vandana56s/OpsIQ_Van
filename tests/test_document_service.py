
import pytest

from backend.services.document_service import (
    DocumentLoadError,
    extract_title,
    load_document,
    load_documents,
    summarize_documents,
)


@pytest.fixture
def knowledge_base(tmp_path):

    folder = tmp_path / "definitions"

    folder.mkdir()

    path = folder / "gmv.md"

    path.write_text(
        "# GMV Definition\n\n"
        "GMV measures merchandise value.",
        encoding="utf-8"
    )

    return tmp_path, path


def test_extract_markdown_title():

    assert extract_title(
        "# GMV Definition\nContent",
        "gmv.md"
    ) == "GMV Definition"


def test_filename_title():

    assert extract_title(
        "Document without heading",
        "kpi_definitions.txt"
    ) == "Kpi Definitions"


def test_load_document(knowledge_base):

    root, path = knowledge_base

    document = load_document(path, root)

    assert document.title == "GMV Definition"

    assert document.category == "definitions"

    assert document.source_path == (
        "definitions/gmv.md"
    )


def test_document_hash(knowledge_base):

    root, path = knowledge_base

    document = load_document(path, root)

    assert len(document.content_hash) == 64


def test_document_id_stability(knowledge_base):

    root, path = knowledge_base

    first = load_document(path, root)

    path.write_text(
        "# Updated GMV Definition\nNew content."
    )

    second = load_document(path, root)

    assert first.document_id == second.document_id

    assert first.content_hash != second.content_hash


def test_empty_document(tmp_path):

    path = tmp_path / "empty.md"

    path.write_text("   ")

    with pytest.raises(DocumentLoadError):

        load_document(path, tmp_path)


def test_unsupported_extension(tmp_path):

    path = tmp_path / "document.csv"

    path.write_text("a,b")

    with pytest.raises(DocumentLoadError):

        load_document(path, tmp_path)


def test_missing_document(tmp_path):

    with pytest.raises(DocumentLoadError):

        load_document(
            tmp_path / "missing.md",
            tmp_path
        )


def test_outside_root(tmp_path):

    root = tmp_path / "knowledge"

    root.mkdir()

    outside = tmp_path / "outside.md"

    outside.write_text("External document")

    with pytest.raises(DocumentLoadError):

        load_document(outside, root)


def test_invalid_encoding(tmp_path):

    path = tmp_path / "invalid.md"

    path.write_bytes(b"\xff\xfe\xff")

    with pytest.raises(DocumentLoadError):

        load_document(path, tmp_path)


def test_load_all_documents(knowledge_base):

    root, _ = knowledge_base

    documents = load_documents(root)

    assert len(documents) == 1


def test_empty_knowledge_base(tmp_path):

    with pytest.raises(DocumentLoadError):

        load_documents(tmp_path)


def test_summary(knowledge_base):

    root, _ = knowledge_base

    documents = load_documents(root)

    summary = summarize_documents(documents)

    assert summary["total_documents"] == 1

    assert summary["category_counts"] == {
        "definitions": 1
    }

    assert "content" not in summary["documents"][0]


def test_character_count(knowledge_base):

    root, path = knowledge_base

    document = load_document(path, root)

    assert document.character_count == len(
        document.content
    )


def test_actual_knowledge_base():

    documents = load_documents()

    assert len(documents) >= 9

    categories = {
        document.category
        for document in documents
    }

    assert {
        "definitions",
        "policies",
        "methodology",
        "governance"
    }.issubset(categories)
