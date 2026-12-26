
import json
import time

from backend.services.vector_store_service import (
    build_vector_store,
    save_vector_store,
    load_vector_store,
)


def main():

    start = time.perf_counter()

    print("Building OpsIQ vector store...")

    store = build_vector_store()

    directory = save_vector_store(store)

    print("Verifying saved index...")

    loaded = load_vector_store(directory)

    elapsed = time.perf_counter() - start

    print("\nVECTOR STORE SUMMARY")

    print(json.dumps(
        loaded.manifest,
        indent=4
    ))

    print(
        "\nIndexed vectors:",
        loaded.index.ntotal
    )

    print(
        "Embedding dimensions:",
        loaded.index.d
    )

    print(
        "Build and verification time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "Saved to:",
        directory
    )


if __name__ == "__main__":

    main()
