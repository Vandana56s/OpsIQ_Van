
import json

from config.settings import BASE_DIR

from config.rag_config import (
    CHUNK_MAX_WORDS,
    CHUNK_OVERLAP_WORDS,
    CHUNKING_STRATEGY,
)

from backend.services.document_service import (
    load_documents
)

from backend.services.chunking_service import (
    chunk_documents,
    summarize_chunks
)


def main():

    documents = load_documents()

    chunks = chunk_documents(documents)

    summary = summarize_chunks(chunks)

    summary["configuration"] = {
        "strategy": CHUNKING_STRATEGY,

        "max_words": CHUNK_MAX_WORDS,

        "overlap_words": CHUNK_OVERLAP_WORDS
    }

    report_dir = (
        BASE_DIR
        / "artifacts"
        / "reports"
        / "rag"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = (
        report_dir / "chunk_inventory.json"
    )

    chunks_path = (
        report_dir / "document_chunks.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    chunks_path.write_text(
        json.dumps(
            [
                chunk.model_dump()
                for chunk in chunks
            ],
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=4))

    print("\nReports saved to:", report_dir)


if __name__ == "__main__":

    main()
