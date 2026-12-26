import hashlib

from pathlib import Path

from config.rag_config import (
    DOCUMENTS_DIR,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    MAX_DOCUMENT_BYTES,
    DOCUMENT_SCHEMA_VERSION,
)

from backend.schemas.document_schemas import (
    KnowledgeDocument,
)


class DocumentLoadError(ValueError):
    pass

def extract_title(content, path):

    for line in content.splitlines():

        if line.startswith("# "):

            title = line[2:].strip()

            if title:
                return title

    return (
        Path(path).stem
        .replace("_", " ")
        .replace("-", " ")
        .title()
    )


def load_document(path, root=DOCUMENTS_DIR):

    root = Path(root).resolve()

    path = Path(path).resolve()

    if not path.is_relative_to(root):

        raise DocumentLoadError(
            "Document is outside the knowledge base."
        )

    if not path.is_file():

        raise DocumentLoadError(
            "Document does not exist."
        )

    if path.suffix.lower() not in (
        SUPPORTED_DOCUMENT_EXTENSIONS
    ):

        raise DocumentLoadError(
            "Unsupported document format."
        )

    if path.stat().st_size > MAX_DOCUMENT_BYTES:

        raise DocumentLoadError(
            "Document exceeds size limit."
        )

    try:

        raw_content = path.read_bytes()

        content = raw_content.decode("utf-8").strip()

    except (OSError, UnicodeError) as exc:

        raise DocumentLoadError(
            f"Unable to read document: {path.name}"
        ) from exc

    if not content:

        raise DocumentLoadError(
            "Document is empty."
        )

    relative_path = path.relative_to(root)

    source_path = relative_path.as_posix()

    category = (
        relative_path.parts[0]
        if len(relative_path.parts) > 1
        else "general"
    )

    document_id = hashlib.sha256(
        source_path.encode("utf-8")
    ).hexdigest()[:16]

    content_hash = hashlib.sha256(
        raw_content
    ).hexdigest()

    return KnowledgeDocument(
        document_id=document_id,

        title=extract_title(content, path),

        category=category,

        source_path=source_path,

        content=content,

        content_hash=content_hash,

        character_count=len(content),

        schema_version=DOCUMENT_SCHEMA_VERSION
    )

def load_documents(root=DOCUMENTS_DIR):

    root = Path(root).resolve()

    if not root.is_dir():

        raise DocumentLoadError(
            "Knowledge base directory does not exist."
        )

    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower()
        in SUPPORTED_DOCUMENT_EXTENSIONS
    )

    if not paths:

        raise DocumentLoadError(
            "No supported documents found."
        )

    documents = [
        load_document(path, root=root)
        for path in paths
    ]

    ids = [
        document.document_id
        for document in documents
    ]

    if len(ids) != len(set(ids)):

        raise DocumentLoadError(
            "Duplicate document identifiers detected."
        )

    return documents


def summarize_documents(documents):

    categories = {}

    for document in documents:

        category = document.category

        categories[category] = (
            categories.get(category, 0) + 1
        )

    return {
        "total_documents": len(documents),

        "total_characters": sum(
            document.character_count
            for document in documents
        ),

        "category_counts": categories,

        "documents": [
            document.model_dump(
                exclude={"content"}
            )
            for document in documents
        ]
    }
