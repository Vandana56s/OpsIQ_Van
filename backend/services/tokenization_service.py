
from functools import lru_cache

from tokenizers import Tokenizer

from config.embedding_config import (
    EMBEDDING_CACHE_DIR,
)

from config.rag_config import (
    MAX_EMBEDDING_TOKENS,
)


@lru_cache(maxsize=1)
def get_tokenizer():

    paths = sorted(
        EMBEDDING_CACHE_DIR.rglob(
            "tokenizer.json"
        )
    )

    if len(paths) != 1:

        raise RuntimeError(
            "Expected exactly one embedding "
            f"tokenizer, found {len(paths)}."
        )

    tokenizer = Tokenizer.from_file(
        str(paths[0])
    )

    tokenizer.no_truncation()
    tokenizer.no_padding()

    return tokenizer


def count_tokens(text, tokenizer=None):

    if not isinstance(text, str):

        raise TypeError(
            "Text must be a string."
        )

    if tokenizer is None:

        tokenizer = get_tokenizer()

    return len(
        tokenizer.encode(text).ids
    )


def validate_chunk_token_lengths(
    chunks,
    tokenizer=None
):

    if not chunks:

        raise ValueError(
            "No chunks provided."
        )

    if tokenizer is None:

        tokenizer = get_tokenizer()

    lengths = []

    for chunk in chunks:

        length = count_tokens(
            chunk.embedding_text,
            tokenizer=tokenizer
        )

        if length > MAX_EMBEDDING_TOKENS:

            raise ValueError(
                f"Chunk {chunk.chunk_id} exceeds "
                f"token limit: {length} > "
                f"{MAX_EMBEDDING_TOKENS}"
            )

        lengths.append(length)

    return {
        "total_chunks": len(chunks),

        "minimum_tokens": min(lengths),

        "maximum_tokens": max(lengths),

        "average_tokens": round(
            sum(lengths) / len(lengths),
            2
        ),

        "token_limit": MAX_EMBEDDING_TOKENS
    }
