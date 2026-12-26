
import json

from types import SimpleNamespace

import numpy as np
import pytest

from backend.services.document_service import (
    load_document,
)

from backend.services.chunking_service import (
    chunk_document,
)

from backend.services.vector_store_service import (
    VectorStoreError,
    create_faiss_index,
    generate_corpus_fingerprint,
    build_vector_store,
    save_vector_store,
    load_vector_store,
    search_vector_store,
)


class MockTokenizer:

    def encode(self, text):

        return SimpleNamespace(
            ids=list(range(len(text.split())))
        )


class MockEmbeddingModel:

    def embed(self, texts, batch_size=16):

        for text in texts:

            vector = np.zeros(
                384,
                dtype=np.float32
            )

            text = text.lower()

            if "cancellation" in text:

                vector[0] = 1.0

            elif "forecast" in text:

                vector[1] = 1.0

            else:

                vector[2] = 1.0

            yield vector


@pytest.fixture
def chunks(tmp_path):

    path = tmp_path / "business.md"

    path.write_text(
        "# Business Knowledge\n\n"
        "## Cancellation Rate\n\n"
        "Cancellation rate definition.\n\n"
        "## Forecasting\n\n"
        "Forecasting predicts demand.",
        encoding="utf-8"
    )

    document = load_document(
        path,
        root=tmp_path
    )

    return chunk_document(document)


@pytest.fixture
def store(chunks):

    return build_vector_store(
        chunks=chunks,
        model=MockEmbeddingModel(),
        tokenizer=MockTokenizer()
    )


def test_index_count(store):

    assert store.index.ntotal == 2


def test_index_dimension(store):

    assert store.index.d == 384


def test_invalid_dimension():

    with pytest.raises(VectorStoreError):

        create_faiss_index(
            np.ones((2, 10))
        )


def test_empty_vectors():

    with pytest.raises(VectorStoreError):

        create_faiss_index(
            np.empty((0, 384))
        )


def test_unnormalized_vectors():

    with pytest.raises(VectorStoreError):

        create_faiss_index(
            np.ones((2, 384))
        )


def test_invalid_values():

    vectors = np.zeros((1, 384))

    vectors[0, 0] = np.nan

    with pytest.raises(VectorStoreError):

        create_faiss_index(vectors)


def test_stable_fingerprint(chunks):

    assert generate_corpus_fingerprint(
        chunks
    ) == generate_corpus_fingerprint(
        chunks
    )


def test_fingerprint_changes(chunks):

    assert generate_corpus_fingerprint(
        chunks
    ) != generate_corpus_fingerprint(
        list(reversed(chunks))
    )


def test_duplicate_chunks(chunks):

    with pytest.raises(VectorStoreError):

        build_vector_store(
            chunks=[chunks[0], chunks[0]],
            model=MockEmbeddingModel(),
            tokenizer=MockTokenizer()
        )


def test_manifest(store):

    assert store.manifest["total_chunks"] == 2

    assert store.manifest[
        "embedding_dimension"
    ] == 384


def test_save_store(store, tmp_path):

    directory = tmp_path / "index"

    save_vector_store(
        store,
        directory
    )

    assert (
        directory / "index.faiss"
    ).exists()

    assert (
        directory / "chunks.json"
    ).exists()

    assert (
        directory / "manifest.json"
    ).exists()


def test_load_store(store, tmp_path):

    directory = tmp_path / "index"

    save_vector_store(
        store,
        directory
    )

    loaded = load_vector_store(
        directory,
        verify_freshness=False
    )

    assert loaded.index.ntotal == 2

    assert loaded.chunks == store.chunks


def test_missing_store(tmp_path):

    with pytest.raises(VectorStoreError):

        load_vector_store(tmp_path)


def test_corrupted_metadata(store, tmp_path):

    directory = tmp_path / "index"

    save_vector_store(
        store,
        directory
    )

    (directory / "chunks.json").write_text(
        "[]"
    )

    with pytest.raises(VectorStoreError):

        load_vector_store(
            directory,
            verify_freshness=False
        )


def test_incompatible_manifest(store, tmp_path):

    directory = tmp_path / "index"

    save_vector_store(
        store,
        directory
    )

    path = directory / "manifest.json"

    manifest = json.loads(
        path.read_text()
    )

    manifest["embedding_model"] = (
        "different-model"
    )

    path.write_text(
        json.dumps(manifest)
    )

    with pytest.raises(VectorStoreError):

        load_vector_store(
            directory,
            verify_freshness=False
        )


def test_semantic_search(store):

    results = search_vector_store(
        "Cancellation policy",
        store,
        top_k=1,
        model=MockEmbeddingModel(),
        tokenizer=MockTokenizer()
    )

    assert len(results) == 1

    assert results[0]["section_title"] == (
        "Cancellation Rate"
    )

    assert results[0]["similarity_score"] == (
        pytest.approx(1.0)
    )


def test_top_k_larger_than_index(store):

    results = search_vector_store(
        "Forecast demand",
        store,
        top_k=5,
        model=MockEmbeddingModel(),
        tokenizer=MockTokenizer()
    )

    assert len(results) == 2


def test_empty_query(store):

    with pytest.raises(ValueError):

        search_vector_store(
            " ",
            store
        )


def test_invalid_top_k(store):

    with pytest.raises(ValueError):

        search_vector_store(
            "Forecast demand",
            store,
            top_k=0
        )


def test_retrieval_metadata(store):

    results = search_vector_store(
        "Forecast demand",
        store,
        top_k=1,
        model=MockEmbeddingModel(),
        tokenizer=MockTokenizer()
    )

    result = results[0]

    assert result["source_path"] == "business.md"

    assert result["chunk_id"]

    assert result["content"]

    assert result["rank"] == 1


def test_stale_index(
    store,
    tmp_path,
    monkeypatch
):

    directory = tmp_path / "index"

    save_vector_store(
        store,
        directory
    )

    path = tmp_path / "updated.md"

    path.write_text(
        "# Updated Knowledge\n\n"
        "New business policy."
    )

    updated_document = load_document(
        path,
        root=tmp_path
    )

    monkeypatch.setattr(
        "backend.services.vector_store_service."
        "load_documents",
        lambda: [updated_document]
    )

    with pytest.raises(
        VectorStoreError,
        match="stale"
    ):

        load_vector_store(directory)
