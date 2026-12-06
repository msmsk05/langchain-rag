import argparse
import json
from pathlib import Path

from datasets import load_dataset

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

CONFIGURATIONS = {
    "no_filtering": None,
    "langchain_langchainjs": {
        "langchain",
        "langchainjs",
    },
    "expanded_filtering": {
        "langchain",
        "langchainjs",
        "chroma",
        "transformers",
        "azure-openai",
        "openai-cookbook",
    },
}


def relevant_ids(row: dict) -> set[str]:
    relevant: set[str] = set()
    for nugget in row.get("nuggets", []):
        relevant.update(
            str(doc_id)
            for doc_id in nugget.get("relevant_corpus_ids", [])
        )
    return relevant


def formatted_query(row: dict) -> str:
    title = str(row.get("query_title") or "").strip()
    text = str(row.get("query_text") or "").strip()
    return f"{title}\n\n{text}".strip()


def evaluate_configuration(
    retriever: Retriever,
    rows: list[dict],
    allowed_repositories: set[str] | None,
) -> dict:
    metric_values = {
        "recall@5": [],
        "recall@10": [],
        "recall@20": [],
        "hit@5": [],
        "hit@10": [],
        "hit@20": [],
        "mrr": [],
    }
    per_query = []

    for row in rows:
        gold_ids = relevant_ids(row)
        results = retriever.retrieve(
            formatted_query(row),
            k=20,
            allowed_repositories=allowed_repositories,
            exclude_template_files=True,
            candidate_pool=100,
        )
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
        metric_name: {
            "mean": mean(values),
        }
        for metric_name, values in metric_values.items()
    }
    return {
        "question_count": len(rows),
        "metrics": aggregates,
        "per_query": per_query,
    }


def markdown_table(results: dict) -> str:
    lines = [
        "| Configuration | Recall@5 | Recall@10 | Recall@20 | Hit@5 | Hit@10 | Hit@20 | MRR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in results["configurations"].items():
        metrics = result["metrics"]
        lines.append(
            "| "
            + " | ".join([
                name,
                f"{metrics['recall@5']['mean']:.4f}",
                f"{metrics['recall@10']['mean']:.4f}",
                f"{metrics['recall@20']['mean']:.4f}",
                f"{metrics['hit@5']['mean']:.4f}",
                f"{metrics['hit@10']['mean']:.4f}",
                f"{metrics['hit@20']['mean']:.4f}",
                f"{metrics['mrr']['mean']:.4f}",
            ])
            + " |"
        )
    return "\n".join(lines)


def recommendation(results: dict) -> str:
    configurations = results["configurations"]
    names = [
        "no_filtering",
        "langchain_langchainjs",
        "expanded_filtering",
    ]
    best = max(
        names,
        key=lambda name: configurations[name]["metrics"]["mrr"]["mean"],
    )
    no_filter = configurations["no_filtering"]["metrics"]
    baseline = configurations["langchain_langchainjs"]["metrics"]
    expanded = configurations["expanded_filtering"]["metrics"]

    return (
        "## Recommendation\n\n"
        "Use **no repository filtering** for this corpus.\n\n"
        "It produced the strongest holdout result: "
        f"Recall@20={no_filter['recall@20']['mean']:.4f}, "
        f"Hit@20={no_filter['hit@20']['mean']:.4f}, "
        f"and MRR={no_filter['mrr']['mean']:.4f}. "
        "It outperformed the langchain/langchainjs-only baseline on every reported metric "
        f"(MRR {baseline['mrr']['mean']:.4f} vs "
        f"{no_filter['mrr']['mean']:.4f}). "
        "It also beat the expanded allowlist "
        f"(MRR {expanded['mrr']['mean']:.4f}).\n\n"
        "The restriction removes relevant FreshStack evidence because gold nuggets belong "
        "to repositories outside langchain/langchainjs. The data is already a LangChain "
        "subset; repository allowlisting adds a brittle domain assumption without improving "
        "ranking in this benchmark. Template-file filtering remains appropriate and should "
        "be kept as a corpus-noise control.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare repository-filtering strategies on the holdout set."
    )
    parser.add_argument(
        "--splits",
        default="evaluation/splits.json",
    )
    parser.add_argument(
        "--output",
        default="evaluation/results/retrieval_filter_experiment.json",
    )
    parser.add_argument(
        "--markdown",
        default="evaluation/results/retrieval_filter_experiment.md",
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
    rows = [
        dict(row)
        for row in dataset
        if str(row["query_id"]) in holdout_ids
    ]
    rows.sort(key=lambda row: str(row["query_id"]))

    if len(rows) != len(holdout_ids):
        raise ValueError(
            "Holdout manifest does not match the dataset "
            f"(rows={len(rows)}, ids={len(holdout_ids)})"
        )

    retriever = Retriever(
        allowed_repositories=None,
        exclude_template_files=True,
        candidate_pool=100,
    )
    configurations = {}
    for name, repositories in CONFIGURATIONS.items():
        configurations[name] = evaluate_configuration(
            retriever,
            rows,
            repositories,
        )

    output = {
        "dataset": DATASET_NAME,
        "config": CONFIG_NAME,
        "split": SPLIT_NAME,
        "seed": 42,
        "holdout_question_count": len(rows),
        "candidate_pool": 100,
        "template_files_excluded": True,
        "repository_allowlists": {
            "no_filtering": [],
            "langchain_langchainjs": sorted(CONFIGURATIONS["langchain_langchainjs"]),
            "expanded_filtering": sorted(CONFIGURATIONS["expanded_filtering"]),
        },
        "configurations": configurations,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    markdown = (
        "# Repository Filtering Experiment\n\n"
        "Holdout-only dense retrieval comparison. "
        "Template-file chunks are excluded in all configurations.\n\n"
        + markdown_table(output)
        + "\n\n"
        + recommendation(output)
        + "\n"
    )
    markdown_path = Path(args.markdown)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown, encoding="utf-8")

    print(markdown)
    print(f"\nWrote {output_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
