from evaluation.retrieval_metrics import (
    recall_at_k,
    hit_at_k,
    reciprocal_rank,
)

retrieved = [
    "doc_1",
    "doc_2",
    "doc_3",
    "doc_4",
    "doc_5",
]

relevant = {
    "doc_3",
    "doc_7",
}

print(
    "Recall@5:",
    recall_at_k(
        retrieved,
        relevant,
        5
    )
)

print(
    "Hit@5:",
    hit_at_k(
        retrieved,
        relevant,
        5
    )
)

print(
    "RR:",
    reciprocal_rank(
        retrieved,
        relevant
    )
)