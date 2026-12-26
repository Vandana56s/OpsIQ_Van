
from types import SimpleNamespace

import pytest

from backend.services.tokenization_service import (
    count_tokens,
    validate_chunk_token_lengths,
)


class MockTokenizer:

    def encode(self, text):

        return SimpleNamespace(
            ids=list(range(len(text.split())))
        )


def test_token_count():

    assert count_tokens(
        "one two three",
        tokenizer=MockTokenizer()
    ) == 3


def test_invalid_text():

    with pytest.raises(TypeError):

        count_tokens(
            123,
            tokenizer=MockTokenizer()
        )


def test_valid_chunk_lengths():

    chunks = [
        SimpleNamespace(
            chunk_id="chunk1",
            embedding_text="one two three"
        )
    ]

    result = validate_chunk_token_lengths(
        chunks,
        tokenizer=MockTokenizer()
    )

    assert result["maximum_tokens"] == 3


def test_oversized_chunk():

    chunks = [
        SimpleNamespace(
            chunk_id="chunk1",
            embedding_text="word " * 300
        )
    ]

    with pytest.raises(ValueError):

        validate_chunk_token_lengths(
            chunks,
            tokenizer=MockTokenizer()
        )


def test_empty_chunks():

    with pytest.raises(ValueError):

        validate_chunk_token_lengths(
            [],
            tokenizer=MockTokenizer()
        )
