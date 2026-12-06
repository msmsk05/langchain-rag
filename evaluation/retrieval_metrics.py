def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:
    """
    Recall@K

    (# relevant docs retrieved in top-k)
    ------------------------------------
    (# total relevant docs)
    """

    if not relevant_ids:
        return 0.0

    top_k = set(
        retrieved_ids[:k]
    )

    hits = len(
        top_k.intersection(
            relevant_ids
        )
    )

    return hits / len(relevant_ids)


def hit_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int
) -> float:
    """
    Hit@K

    1 if any relevant doc appears in top-k
    else 0
    """

    top_k = set(
        retrieved_ids[:k]
    )

    return float(
        len(
            top_k.intersection(
                relevant_ids
            )
        ) > 0
    )


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str]
) -> float:
    """
    Reciprocal Rank

    1/rank of first relevant result
    """

    for rank, doc_id in enumerate(
        retrieved_ids,
        start=1
    ):
        if doc_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def mean(values: list[float]) -> float:
    if not values:
        return 0.0

    return sum(values) / len(values)