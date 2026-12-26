
import hashlib
import json

from pathlib import Path
from dataclasses import dataclass
from datetime import datetime, timezone

import faiss
import numpy as np

from config.embedding_config import (
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    VECTOR_STORE_DIR,
)

from config.rag_config import (
    VECTOR_STORE_SCHEMA_VERSION,
    VECTOR_INDEX_TYPE,
    CHUNK_MAX_WORDS,
    CHUNK_OVERLAP_WORDS,
    CHUNKING_STRATEGY,
    MAX_EMBEDDING_TOKENS,
    DEFAULT_TOP_K,
    MAX_TOP_K,
)

from backend.schemas.document_schemas import (
    DocumentChunk,
)

from backend.services.document_service import (
    load_documents,
)

from backend.services.chunking_service import (
    chunk_documents,
)

from backend.services.embedding_service import (
    embed_texts,
    embed_query,
)

from backend.services.tokenization_service import (
    validate_chunk_token_lengths,
    count_tokens,
)


class VectorStoreError(RuntimeError):
    pass


@dataclass
class VectorStore:

    index: faiss.Index

    chunks: list[DocumentChunk]

    manifest: dict


def generate_corpus_fingerprint(chunks):

    payload = {
        "embedding_model": EMBEDDING_MODEL,

        "embedding_dimension": EMBEDDING_DIMENSION,

        "chunking_strategy": CHUNKING_STRATEGY,

        "max_words": CHUNK_MAX_WORDS,

        "overlap_words": CHUNK_OVERLAP_WORDS,

        "max_embedding_tokens": MAX_EMBEDDING_TOKENS,

        "schema_version": VECTOR_STORE_SCHEMA_VERSION,

        "chunks": [
            chunk.model_dump(mode="json")
            for chunk in chunks
        ]
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def calculate_file_hash(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def create_faiss_index(vectors):

    vectors = np.ascontiguousarray(
        vectors,
        dtype=np.float32
    )

    if vectors.ndim != 2:

        raise VectorStoreError(
            "Expected a two-dimensional matrix."
        )

    if vectors.shape[0] == 0:

        raise VectorStoreError(
            "No vectors to index."
        )

    if vectors.shape[1] != EMBEDDING_DIMENSION:

        raise VectorStoreError(
            "Invalid embedding dimension."
        )

    if not np.isfinite(vectors).all():

        raise VectorStoreError(
            "Invalid embedding values."
        )

    norms = np.linalg.norm(
        vectors,
        axis=1
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-5
    ):

        raise VectorStoreError(
            "Embeddings must be normalized."
        )

    index = faiss.IndexFlatIP(
        EMBEDDING_DIMENSION
    )

    index.add(vectors)

    return index


def create_manifest(chunks, token_summary):

    return {
        "schema_version": (
            VECTOR_STORE_SCHEMA_VERSION
        ),

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "embedding_model": EMBEDDING_MODEL,

        "embedding_dimension": (
            EMBEDDING_DIMENSION
        ),

        "index_type": VECTOR_INDEX_TYPE,

        "similarity_metric": (
            "cosine_via_normalized_inner_product"
        ),

        "normalized_embeddings": True,

        "total_chunks": len(chunks),

        "total_documents": len({
            chunk.document_id
            for chunk in chunks
        }),

        "corpus_fingerprint": (
            generate_corpus_fingerprint(chunks)
        ),

        "chunking_configuration": {
            "strategy": CHUNKING_STRATEGY,

            "max_words": CHUNK_MAX_WORDS,

            "overlap_words": CHUNK_OVERLAP_WORDS
        },

        "token_summary": token_summary
    }


def build_vector_store(
    chunks=None,
    model=None,
    tokenizer=None
):

    if chunks is None:

        documents = load_documents()

        chunks = chunk_documents(
            documents
        )

    if not chunks:

        raise VectorStoreError(
            "No document chunks available."
        )

    chunk_ids = [
        chunk.chunk_id
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):

        raise VectorStoreError(
            "Duplicate chunk IDs."
        )

    token_summary = (
        validate_chunk_token_lengths(
            chunks,
            tokenizer=tokenizer
        )
    )

    texts = [
        chunk.embedding_text
        for chunk in chunks
    ]

    vectors = embed_texts(
        texts,
        model=model
    )

    index = create_faiss_index(
        vectors
    )

    manifest = create_manifest(
        chunks,
        token_summary
    )

    return VectorStore(
        index=index,

        chunks=chunks,

        manifest=manifest
    )


def save_vector_store(
    store,
    directory=VECTOR_STORE_DIR
):

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    if store.index.ntotal != len(store.chunks):

        raise VectorStoreError(
            "Index and metadata count mismatch."
        )

    index_path = directory / "index.faiss"

    chunks_path = directory / "chunks.json"

    manifest_path = directory / "manifest.json"

    faiss.write_index(
        store.index,
        str(index_path)
    )

    chunks_path.write_text(
        json.dumps(
            [
                chunk.model_dump(mode="json")
                for chunk in store.chunks
            ],
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    manifest = dict(store.manifest)

    manifest["file_hashes"] = {
        "index.faiss": calculate_file_hash(
            index_path
        ),

        "chunks.json": calculate_file_hash(
            chunks_path
        )
    }

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return directory


def validate_manifest(manifest):

    expected = {
        "schema_version": (
            VECTOR_STORE_SCHEMA_VERSION
        ),

        "embedding_model": EMBEDDING_MODEL,

        "embedding_dimension": (
            EMBEDDING_DIMENSION
        ),

        "index_type": VECTOR_INDEX_TYPE,

        "normalized_embeddings": True
    }

    for key, value in expected.items():

        if manifest.get(key) != value:

            raise VectorStoreError(
                f"Incompatible manifest field: {key}"
            )

    if not isinstance(
        manifest.get("file_hashes"),
        dict
    ):

        raise VectorStoreError(
            "Missing artifact hashes."
        )



def load_vector_store(
    directory=VECTOR_STORE_DIR,
    verify_freshness=True
):

    directory = Path(directory)

    index_path = directory / "index.faiss"

    chunks_path = directory / "chunks.json"

    manifest_path = directory / "manifest.json"

    for path in [
        index_path,
        chunks_path,
        manifest_path
    ]:

        if not path.is_file():

            raise VectorStoreError(
                f"Missing vector store file: "
                f"{path.name}"
            )

    try:

        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        validate_manifest(manifest)

        for path in [
            index_path,
            chunks_path
        ]:

            expected_hash = (
                manifest["file_hashes"].get(
                    path.name
                )
            )

            if calculate_file_hash(path) != (
                expected_hash
            ):

                raise VectorStoreError(
                    f"Artifact hash mismatch: "
                    f"{path.name}"
                )

        raw_chunks = json.loads(
            chunks_path.read_text(
                encoding="utf-8"
            )
        )

        chunks = [
            DocumentChunk.model_validate(item)
            for item in raw_chunks
        ]

        index = faiss.read_index(
            str(index_path)
        )

    except VectorStoreError:

        raise

    except Exception as exc:

        raise VectorStoreError(
            f"Unable to load vector store: {exc}"
        ) from exc

    if not isinstance(index, faiss.IndexFlatIP):

        raise VectorStoreError(
            "Unexpected FAISS index type."
        )

    if index.d != EMBEDDING_DIMENSION:

        raise VectorStoreError(
            "Index dimension mismatch."
        )

    if (
        index.ntotal != len(chunks)
        or index.ntotal != manifest.get(
            "total_chunks"
        )
        or index.ntotal == 0
    ):

        raise VectorStoreError(
            "Vector count mismatch."
        )

    if len({
        chunk.chunk_id
        for chunk in chunks
    }) != len(chunks):

        raise VectorStoreError(
            "Duplicate chunk IDs."
        )

    if generate_corpus_fingerprint(chunks) != (
        manifest.get("corpus_fingerprint")
    ):

        raise VectorStoreError(
            "Stored corpus fingerprint mismatch."
        )

    if verify_freshness:

        current_chunks = chunk_documents(
            load_documents()
        )

        current_fingerprint = (
            generate_corpus_fingerprint(
                current_chunks
            )
        )

        if current_fingerprint != (
            manifest["corpus_fingerprint"]
        ):

            raise VectorStoreError(
                "Vector store is stale. "
                "Rebuild the index."
            )

    return VectorStore(
        index=index,

        chunks=chunks,

        manifest=manifest
    )


def search_vector_store(
    query,
    store,
    top_k=DEFAULT_TOP_K,
    model=None,
    tokenizer=None
):

    if not isinstance(query, str):

        raise TypeError(
            "Query must be a string."
        )

    query = query.strip()

    if not query:

        raise ValueError(
            "Query cannot be empty."
        )

    if (
        type(top_k) is not int
        or not 1 <= top_k <= MAX_TOP_K
    ):

        raise ValueError(
            f"top_k must be between "
            f"1 and {MAX_TOP_K}."
        )

    if count_tokens(
        query,
        tokenizer=tokenizer
    ) > MAX_EMBEDDING_TOKENS:

        raise ValueError(
            "Query exceeds embedding token limit."
        )

    if store.index.ntotal != len(store.chunks):

        raise VectorStoreError(
            "Index and metadata count mismatch."
        )

    query_vector = embed_query(
        query,
        model=model
    )

    query_matrix = np.ascontiguousarray(
        query_vector.reshape(1, -1),
        dtype=np.float32
    )

    k = min(
        top_k,
        store.index.ntotal
    )

    scores, indices = store.index.search(
        query_matrix,
        k
    )

    results = []

    for score, position in zip(
        scores[0],
        indices[0]
    ):

        if position < 0:

            continue

        chunk = store.chunks[int(position)]

        results.append({
            "rank": len(results) + 1,

            "similarity_score": float(
                np.clip(score, -1.0, 1.0)
            ),

            "chunk_id": chunk.chunk_id,

            "document_id": chunk.document_id,

            "document_title": (
                chunk.document_title
            ),

            "section_title": chunk.section_title,

            "category": chunk.category,

            "source_path": chunk.source_path,

            "content": chunk.content
        })

    return results
