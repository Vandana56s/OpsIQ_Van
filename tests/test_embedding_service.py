
import numpy as np
import pytest

from backend.services.embedding_service import (
    validate_texts,
    normalize_embeddings,
    embed_texts,
    embed_query,
    cosine_similarity,
)


class MockEmbeddingModel:

    def embed(self, texts, batch_size=16):

        for text in texts:

            vector = np.zeros(
                384,
                dtype=np.float32
            )

            vector[0] = 3.0

            vector[1] = 4.0

            yield vector


def test_validate_texts():

    assert validate_texts(
        ["  hello  "]
    ) == ["hello"]


def test_empty_text_list():

    with pytest.raises(ValueError):

        validate_texts([])


def test_empty_text():

    with pytest.raises(ValueError):

        validate_texts(["  "])


def test_invalid_text_type():

    with pytest.raises(TypeError):

        validate_texts([123])


def test_invalid_input_type():

    with pytest.raises(TypeError):

        validate_texts("hello")


def test_normalization():

    vectors = normalize_embeddings(
        [[3.0, 4.0]]
    )

    assert np.allclose(
        vectors,
        [[0.6, 0.8]]
    )


def test_zero_vector():

    with pytest.raises(ValueError):

        normalize_embeddings(
            [[0.0, 0.0]]
        )


def test_invalid_embedding_values():

    with pytest.raises(ValueError):

        normalize_embeddings(
            [[np.nan, 1.0]]
        )


def test_embedding_shape():

    vectors = embed_texts(
        ["hello", "world"],
        model=MockEmbeddingModel()
    )

    assert vectors.shape == (2, 384)


def test_embedding_dtype():

    vectors = embed_texts(
        ["hello"],
        model=MockEmbeddingModel()
    )

    assert vectors.dtype == np.float32


def test_embedding_unit_norm():

    vectors = embed_texts(
        ["hello", "world"],
        model=MockEmbeddingModel()
    )

    assert np.allclose(
        np.linalg.norm(vectors, axis=1),
        [1.0, 1.0]
    )


def test_query_shape():

    vector = embed_query(
        "What is GMV?",
        model=MockEmbeddingModel()
    )

    assert vector.shape == (384,)


def test_identical_similarity():

    assert cosine_similarity(
        [1, 0],
        [1, 0]
    ) == pytest.approx(1.0)


def test_orthogonal_similarity():

    assert cosine_similarity(
        [1, 0],
        [0, 1]
    ) == pytest.approx(0.0)


def test_opposite_similarity():

    assert cosine_similarity(
        [1, 0],
        [-1, 0]
    ) == pytest.approx(-1.0)


def test_similarity_dimension_mismatch():

    with pytest.raises(ValueError):

        cosine_similarity(
            [1, 0],
            [1, 0, 0]
        )


def test_similarity_zero_vector():

    with pytest.raises(ValueError):

        cosine_similarity(
            [0, 0],
            [1, 0]
        )
