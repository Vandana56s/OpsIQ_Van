
import hashlib
import json
import re

from config.rag_config import (
    CHUNK_MAX_WORDS,
    CHUNK_OVERLAP_WORDS,
    CHUNK_SCHEMA_VERSION,
    CHUNKING_STRATEGY,
)

from backend.schemas.document_schemas import (
    KnowledgeDocument,
    DocumentChunk,
)


def validate_chunk_settings(
    max_words,
    overlap_words
):

    if type(max_words) is not int:

        raise TypeError(
            "max_words must be an integer."
        )

    if type(overlap_words) is not int:

        raise TypeError(
            "overlap_words must be an integer."
        )

    if max_words <= 0:

        raise ValueError(
            "max_words must be positive."
        )

    if not 0 <= overlap_words < max_words:

        raise ValueError(
            "Overlap must be non-negative "
            "and smaller than chunk size."
        )


def split_markdown_sections(
    content,
    document_title
):

    sections = []

    current_title = document_title

    current_lines = []

    inside_code_block = False

    def save_section():

        body = "\n".join(
            current_lines
        ).strip()

        if body:

            sections.append({
                "section_title": current_title,
                "content": body
            })

    for line in content.splitlines():

        if line.strip().startswith("```"):

            inside_code_block = (
                not inside_code_block
            )

            current_lines.append(line)

            continue

        heading = re.match(
            r"^(#{1,6})\s+(.+?)\s*$",
            line
        )

        if heading and not inside_code_block:

            save_section()

            current_title = (
                heading.group(2).strip()
            )

            current_lines = []

        else:

            current_lines.append(line)

    save_section()

    return sections


def split_text_with_overlap(
    text,
    max_words=CHUNK_MAX_WORDS,
    overlap_words=CHUNK_OVERLAP_WORDS
):

    validate_chunk_settings(
        max_words,
        overlap_words
    )

    matches = list(
        re.finditer(r"\S+", text)
    )

    if not matches:

        return []

    if len(matches) <= max_words:

        return [text.strip()]

    chunks = []

    start = 0

    while start < len(matches):

        end = min(
            start + max_words,
            len(matches)
        )

        char_start = matches[start].start()

        char_end = matches[end - 1].end()

        chunk = text[
            char_start:char_end
        ]

        chunks.append(chunk)

        if end == len(matches):

            break

        start = end - overlap_words

    return chunks


def generate_chunk_id(
    document,
    section_index,
    chunk_index,
    content,
    max_words,
    overlap_words
):

    payload = {
        "document_id": document.document_id,

        "document_hash": document.content_hash,

        "section_index": section_index,

        "chunk_index": chunk_index,

        "content": content,

        "max_words": max_words,

        "overlap_words": overlap_words,

        "strategy": CHUNKING_STRATEGY,

        "schema_version": CHUNK_SCHEMA_VERSION
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:24]



def chunk_document(
    document,
    max_words=CHUNK_MAX_WORDS,
    overlap_words=CHUNK_OVERLAP_WORDS
):

    validate_chunk_settings(
        max_words,
        overlap_words
    )

    sections = split_markdown_sections(
        document.content,
        document.title
    )

    chunks = []

    for section_index, section in enumerate(
        sections
    ):

        pieces = split_text_with_overlap(
            section["content"],
            max_words=max_words,
            overlap_words=overlap_words
        )

        for chunk_index, content in enumerate(
            pieces
        ):

            section_title = (
                section["section_title"]
            )

            embedding_text = (
                f"{document.title}\n\n"
                f"{section_title}\n\n"
                f"{content}"
            )

            chunk_id = generate_chunk_id(
                document=document,

                section_index=section_index,

                chunk_index=chunk_index,

                content=content,

                max_words=max_words,

                overlap_words=overlap_words
            )

            chunk = DocumentChunk(
                chunk_id=chunk_id,

                document_id=document.document_id,

                document_title=document.title,

                category=document.category,

                source_path=document.source_path,

                document_hash=document.content_hash,

                section_title=section_title,

                section_index=section_index,

                chunk_index=chunk_index,

                content=content,

                embedding_text=embedding_text,

                word_count=len(content.split()),

                schema_version=CHUNK_SCHEMA_VERSION
            )

            chunks.append(chunk)

    return chunks


def chunk_documents(
    documents,
    max_words=CHUNK_MAX_WORDS,
    overlap_words=CHUNK_OVERLAP_WORDS
):

    validate_chunk_settings(
        max_words,
        overlap_words
    )

    all_chunks = []

    for document in documents:

        chunks = chunk_document(
            document,
            max_words=max_words,
            overlap_words=overlap_words
        )

        if not chunks:

            raise ValueError(
                f"No chunks generated for "
                f"{document.source_path}"
            )

        all_chunks.extend(chunks)

    if not all_chunks:

        raise ValueError(
            "No document chunks generated."
        )

    ids = [
        chunk.chunk_id
        for chunk in all_chunks
    ]

    if len(ids) != len(set(ids)):

        raise ValueError(
            "Duplicate chunk IDs detected."
        )

    return all_chunks


def summarize_chunks(chunks):

    if not chunks:

        raise ValueError(
            "Cannot summarize empty chunks."
        )

    category_counts = {}

    document_counts = {}

    for chunk in chunks:

        category_counts[chunk.category] = (
            category_counts.get(
                chunk.category, 0
            ) + 1
        )

        document_counts[chunk.source_path] = (
            document_counts.get(
                chunk.source_path, 0
            ) + 1
        )

    word_counts = [
        chunk.word_count
        for chunk in chunks
    ]

    return {
        "total_chunks": len(chunks),

        "total_documents": len(
            document_counts
        ),

        "minimum_words": min(word_counts),

        "maximum_words": max(word_counts),

        "average_words": round(
            sum(word_counts) / len(chunks),
            2
        ),

        "total_indexed_words": sum(
            word_counts
        ),

        "category_counts": category_counts,

        "document_counts": document_counts
    }
