
import math


def evaluate_ranking(
    retrieved_ids,
    relevant_ids,
    k
):

    if type(k) is not int or k <= 0:

        raise ValueError(
            "k must be a positive integer."
        )

    relevant = set(relevant_ids)

    if not relevant:

        raise ValueError(
            "Relevant documents are required."
        )

    retrieved = retrieved_ids[:k]

    seen = set()

    relevance = []

    for item in retrieved:

        is_relevant = (
            item in relevant
            and item not in seen
        )

        relevance.append(
            int(is_relevant)
        )

        seen.add(item)

    hits = sum(relevance)

    precision = hits / k

    recall = hits / len(relevant)

    hit_rate = float(hits > 0)

    reciprocal_rank = 0.0

    for rank, value in enumerate(
        relevance,
        start=1
    ):

        if value:

            reciprocal_rank = 1 / rank

            break

    dcg = sum(
        value / math.log2(rank + 1)

        for rank, value in enumerate(
            relevance,
            start=1
        )
    )

    ideal_hits = min(
        k,
        len(relevant)
    )

    idcg = sum(
        1 / math.log2(rank + 1)

        for rank in range(
            1,
            ideal_hits + 1
        )
    )

    ndcg = dcg / idcg

    return {
        "precision_at_k": precision,

        "recall_at_k": recall,

        "hit_rate": hit_rate,

        "reciprocal_rank": reciprocal_rank,

        "ndcg_at_k": ndcg,

        "relevant_retrieved": hits
    }
