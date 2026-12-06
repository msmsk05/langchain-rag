import argparse
import json
import random
from pathlib import Path
from typing import Callable, Iterable

from datasets import load_dataset

from app.bm25_retriever import BM25Retriever
from app.retriever import Retriever
from evaluation.retrieval_metrics import (
    hit_at_k,
    mean,
    recall_at_k,
    reciprocal_rank,
)
from evaluation.splits import load_splits


DATASET_NAME = "freshstack/queries-oct-2024"
CONFIG_NAME = "langchain"
SPLIT_NAME = "test"
SEED = 42


def relevant_ids(row: dict) -> set[str]:
    relevant: set[str] = set()
    for nugget in row.get("nuggets", []):
        relevant.update(str(doc_id) for doc_id in nugget.get("relevant_corpus_ids", []))
    return relevant


def formatted_query(row: dict) -> str:
    title = str(row.get("query_title") or "").strip()
    text = str(row.get("query_text") or "").strip()
    return f"{title}\n\n{text}".strip()


def bootstrap_interval(
    values: Iterable[float],
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = SEED,
) -> dict[str, float]:
    data = list(values)
    if not data:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        sample = [data[rng.randrange(len(data))] for _ in range(len(data))]
        means.append(mean(sample))

    means.sort()
    tail = (1.0 - confidence) / 2.0
    low_index = int((tail * len(means)))
    high_index = min(len(means) - 1, int(((1.0 - tail) * len(means))))

    return {
        "mean": mean(data),
        "low": means[low_index],
        "high": means[high_index],
    }


def summarize_metric(
    values: Iterable[float],
    seed: int,
) -> dict[str, float]:
    return bootstrap_interval(values, seed=seed)


def evaluate_retriever(
    retriever,
    rows: list[dict],
    k: int = 20,
) -> dict:
    per_query: list[dict] = []

    metric_values = {
        "recall@5": [],
        "recall@10": [],
        "recall@20": [],
        "hit@5": [],
        "hit@10": [],
        "hit@20": [],
        "mrr": [],
    }

    for row in rows:
        gold_ids = relevant_ids(row)
        results = retriever.retrieve(formatted_query(row), k=k)
        retrieved_ids = [str(result["id"]) for result in results]

        scores = {
            "recall@5": recall_at_k(retrieved_ids, gold_ids, 5),
            "recall@10": recall_at_k(retrieved_ids, gold_ids, 10),
            "recall@20": recall_at_k(retrieved_ids, gold_ids, 20),
            "hit@5": hit_at_k(retrieved_ids, gold_ids, 5),
            "hit@10": hit_at_k(retrieved_ids, gold_ids, 10),
            "hit@20": hit_at_k(retrieved_ids, gold_ids, 20),
            "mrr": reciprocal_rank(retrieved_ids, gold_ids),
        }

        for metric_name, score in scores.items():
            metric_values[metric_name].append(score)

        per_query.append({
            "query_id": str(row["query_id"]),
            "gold_corpus_ids": sorted(gold_ids),
            "retrieved_ids": retrieved_ids,
            "metrics": scores,
        })

    aggregates = {
        metric_name: summarize_metric(values, SEED)
        for metric_name, values in metric_values.items()
    }
    return {
        "question_count": len(rows),
        "metrics": aggregates,
        "per_query": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate dense and BM25 retrieval on the deterministic holdout set."
    )
    parser.add_argument(
        "--splits",
        default="evaluation/splits.json",
        help="Path to evaluation/splits.json.",
    )
    parser.add_argument(
        "--output",
        default="evaluation/results/retrieval_holdout.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--dense-k",
        type=int,
        default=20,
        help="Number of dense results to retain.",
    )
    parser.add_argument(
        "--skip-bm25",
        action="store_true",
        help="Evaluate dense retrieval only.",
    )
    args = parser.parse_args()

    split_path = Path(args.splits)
    if not split_path.exists():
        raise FileNotFoundError(
            f"{split_path} does not exist. Run: python -m evaluation.splits"
        )

    splits = load_splits(split_path)
    holdout_ids = set(splits["holdout"])

    dataset = load_dataset(DATASET_NAME, CONFIG_NAME, split=SPLIT_NAME)
    holdout_rows = [
        dict(row)
        for row in dataset
        if str(row["query_id"]) in holdout_ids
    ]
    holdout_rows.sort(key=lambda row: str(row["query_id"]))

    if len(holdout_rows) != len(holdout_ids):
        raise ValueError(
            "Holdout manifest does not match the dataset "
            f"(rows={len(holdout_rows)}, ids={len(holdout_ids)})"
        )

    output = {
        "dataset": DATASET_NAME,
        "config": CONFIG_NAME,
        "split": SPLIT_NAME,
        "seed": SEED,
        "holdout_query_ids": sorted(holdout_ids),
        "dense": evaluate_retriever(
            Retriever(),
            holdout_rows,
            k=args.dense_k,
        ),
    }

    if not args.skip_bm25:
        output["bm25"] = evaluate_retriever(
            BM25Retriever(),
            holdout_rows,
            k=max(args.dense_k, 20),
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(
        json.dumps(
            {
                "question_count": len(holdout_rows),
                "output": str(output_path),
                "dense_metrics": output["dense"]["metrics"],
                "bm25_metrics": (
                    output["bm25"]["metrics"] if "bm25" in output else None
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
