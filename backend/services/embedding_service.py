
from functools import lru_cache

import numpy as np

from fastembed import TextEmbedding

from config.embedding_config import (
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_THREADS,
    EMBEDDING_CACHE_DIR,
)


@lru_cache(maxsize=1)
def get_embedding_model():

    EMBEDDING_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    return TextEmbedding(
        model_name=EMBEDDING_MODEL,

        cache_dir=str(
            EMBEDDING_CACHE_DIR
        ),

        threads=EMBEDDING_THREADS
    )
def validate_texts(texts):

    if not isinstance(texts, list):

        raise TypeError(
            "Texts must be a list."
        )

    if not texts:

        raise ValueError(
            "At least one text is required."
        )

    cleaned = []

    for text in texts:

        if not isinstance(text, str):

            raise TypeError(
                "Every text must be a string."
            )

        text = text.strip()

        if not text:

            raise ValueError(
                "Empty text is not allowed."
            )

        cleaned.append(text)

    return cleaned



def normalize_embeddings(vectors):

    vectors = np.asarray(
        vectors,
        dtype=np.float32
    )

    if vectors.ndim != 2:

        raise ValueError(
            "Expected a two-dimensional array."
        )

    if not np.isfinite(vectors).all():

        raise ValueError(
            "Embeddings contain invalid values."
        )

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    if np.any(norms == 0):

        raise ValueError(
            "Zero-length embedding detected."
        )

    return vectors / norms


def embed_texts(texts, model=None):

    cleaned = validate_texts(texts)

    if model is None:

        model = get_embedding_model()

    vectors = np.asarray(
        list(
            model.embed(
                cleaned,
                batch_size=EMBEDDING_BATCH_SIZE
            )
        ),
        dtype=np.float32
    )

    expected_shape = (
        len(cleaned),
        EMBEDDING_DIMENSION
    )

    if vectors.shape != expected_shape:

        raise ValueError(
            f"Unexpected embedding shape: "
            f"{vectors.shape}. "
            f"Expected: {expected_shape}"
        )

    return normalize_embeddings(
        vectors
    )


def embed_query(query, model=None):

    vectors = embed_texts(
        [query],
        model=model
    )

    return vectors[0]


def cosine_similarity(vector_a, vector_b):

    a = np.asarray(
        vector_a,
        dtype=np.float32
    )

    b = np.asarray(
        vector_b,
        dtype=np.float32
    )

    if (
        a.ndim != 1
        or b.ndim != 1
        or a.shape != b.shape
    ):

        raise ValueError(
            "Vectors must have matching dimensions."
        )

    if (
        not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):

        raise ValueError(
            "Vectors contain invalid values."
        )

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:

        raise ValueError(
            "Cosine similarity is undefined "
            "for zero vectors."
        )

    score = np.dot(a, b) / denominator

    return float(
        np.clip(score, -1.0, 1.0)
    )
