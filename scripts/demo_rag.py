
from backend.services.rag_service import (
    answer_knowledge_question,
)

from backend.services.vector_store_service import (
    load_vector_store,
)


def main():

    store = load_vector_store()

    questions = [
        "How is GMV calculated?",

        "When should management escalate "
        "cancellations?",

        "Which models are combined in "
        "the hybrid demand forecast?",

        "Can calendar events prove "
        "business causation?",

        "What was Olist's actual revenue "
        "in December 2026?",

        "Who won the cricket world cup?"
    ]

    for question in questions:

        result = answer_knowledge_question(
            question,
            store=store
        )

        print("\n" + "=" * 70)

        print("QUESTION:", question)

        print("STATUS:", result["status"])

        print(
            "ANSWERABLE:",
            result["answerable"]
        )

        print(
            "RETRIEVED:",
            result["retrieved_count"]
        )

        print(
            "CITATIONS:",
            result["citation_count"]
        )

        print(
            "SELECTION METHOD:",
            result["selection_method"]
        )

        print(
            "ATTEMPTS:",
            result["attempt_count"]
        )

        print(
            "LATENCY:",
            result["execution_time_ms"],
            "ms"
        )

        print("\nANSWER:\n")

        print(result["answer"])


if __name__ == "__main__":

    main()
