
import json

from config.settings import BASE_DIR

from backend.services.document_service import (
    load_documents,
    summarize_documents,
)


def main():

    documents = load_documents()

    summary = summarize_documents(
        documents
    )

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

    output_path = (
        report_dir
        / "knowledge_base_inventory.json"
    )

    output_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print(
        "Total documents:",
        summary["total_documents"]
    )

    print(
        "Total characters:",
        summary["total_characters"]
    )

    print(
        "Categories:",
        summary["category_counts"]
    )

    print(
        "Report saved to:",
        output_path
    )


if __name__ == "__main__":

    main()
