from pathlib import Path

from datasets import load_dataset

from app.retriever import Retriever

from evaluation.retrieval_metrics import (
    recall_at_k,
    hit_at_k,
    reciprocal_rank,
    mean,
)
from evaluation.splits import load_splits


retriever = Retriever()

split_path = Path("evaluation/splits.json")
if not split_path.exists():
    raise FileNotFoundError(
        "evaluation/splits.json does not exist. "
        "Run: python -m evaluation.splits"
    )
holdout_ids = set(load_splits(split_path)["holdout"])

dataset = load_dataset(
    "freshstack/queries-oct-2024",
    "langchain",
    split="test"
)

rows = [
    dict(row)
    for row in dataset
    if str(row["query_id"]) in holdout_ids
]
rows.sort(key=lambda row: str(row["query_id"]))
sample_size = len(rows)

recall_5_scores = []
recall_10_scores = []
recall_20_scores = []

hit_5_scores = []
hit_10_scores = []
hit_20_scores = []

rr_scores = []


for i, row in enumerate(rows):

    query = f"""
{row["query_title"]}

{row["query_text"]}
"""

    gold_ids = set()

    for nugget in row["nuggets"]:
        gold_ids.update(
            nugget["relevant_corpus_ids"]
        )

    results = retriever.retrieve(
        query,
        k=20
    )

    retrieved_ids = [
        r["id"]
        for r in results
    ]

    recall_5_scores.append(
        recall_at_k(
            retrieved_ids,
            gold_ids,
            5
        )
    )

    recall_10_scores.append(
        recall_at_k(
            retrieved_ids,
            gold_ids,
            10
        )
    )

    recall_20_scores.append(
        recall_at_k(
            retrieved_ids,
            gold_ids,
            20
        )
    )

    hit_5_scores.append(
        hit_at_k(
            retrieved_ids,
            gold_ids,
            5
        )
    )

    hit_10_scores.append(
        hit_at_k(
            retrieved_ids,
            gold_ids,
            10
        )
    )

    hit_20_scores.append(
        hit_at_k(
            retrieved_ids,
            gold_ids,
            20
        )
    )

    rr_scores.append(
        reciprocal_rank(
            retrieved_ids,
            gold_ids
        )
    )

    print(
        f"Evaluated {i + 1}/{sample_size}"
    )


print("\n" + "=" * 50)
print("RETRIEVAL EVALUATION")
print("=" * 50)

print(
    f"Recall@5:  {mean(recall_5_scores):.4f}"
)

print(
    f"Recall@10: {mean(recall_10_scores):.4f}"
)

print(
    f"Recall@20: {mean(recall_20_scores):.4f}"
)

print()

print(
    f"Hit@5:     {mean(hit_5_scores):.4f}"
)

print(
    f"Hit@10:    {mean(hit_10_scores):.4f}"
)

print(
    f"Hit@20:    {mean(hit_20_scores):.4f}"
)

print()

print(
    f"MRR:       {mean(rr_scores):.4f}"
)