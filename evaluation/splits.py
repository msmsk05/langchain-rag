import argparse
import json
import random
from pathlib import Path
from typing import Iterable, Mapping, Sequence


SEED = 42
SPLIT_RATIOS = {
    "development": 0.40,
    "validation": 0.20,
    "holdout": 0.40,
}


def split_query_ids(
    query_ids: Iterable[str],
    seed: int = SEED,
) -> dict[str, list[str]]:
    """Split query IDs deterministically while preserving every query exactly once."""
    unique_ids = sorted(set(str(query_id) for query_id in query_ids))
    if not unique_ids:
        raise ValueError("At least one query ID is required")

    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    development_count = round(len(unique_ids) * SPLIT_RATIOS["development"])
    validation_count = round(len(unique_ids) * SPLIT_RATIOS["validation"])

    development = unique_ids[:development_count]
    validation = unique_ids[
        development_count:development_count + validation_count
    ]
    holdout = unique_ids[development_count + validation_count:]

    return {
        "development": development,
        "validation": validation,
        "holdout": holdout,
    }


def validate_splits(
    splits: Mapping[str, Sequence[str]],
    source_query_ids: Iterable[str],
) -> None:
    source = set(str(query_id) for query_id in source_query_ids)
    partitioned: list[str] = []

    for split_name in SPLIT_RATIOS:
        if split_name not in splits:
            raise ValueError(f"Missing split: {split_name}")
        partitioned.extend(str(query_id) for query_id in splits[split_name])

    partitioned_set = set(partitioned)
    if len(partitioned) != len(partitioned_set):
        raise ValueError("A query ID appears in more than one split")
    if partitioned_set != source:
        missing = source - partitioned_set
        extra = partitioned_set - source
        raise ValueError(
            f"Split/query mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
        )


def load_splits(path: str | Path) -> dict[str, list[str]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    required = {"seed", "ratios", "splits"}
    missing = required - set(manifest)
    if missing:
        raise ValueError(
            f"Invalid split manifest; missing keys: {sorted(missing)}"
        )

    splits = manifest["splits"]
    validate_split_shape(splits)
    return splits


def validate_split_shape(splits: Mapping[str, Sequence[str]]) -> None:
    missing = set(SPLIT_RATIOS) - set(splits)
    if missing:
        raise ValueError(
            f"Split manifest is missing partitions: {sorted(missing)}"
        )


def load_query_rows(dataset_name: str = "freshstack/queries-oct-2024"):
    from datasets import load_dataset

    return load_dataset(dataset_name, "langchain", split="test")


def create_split_manifest(
    output_path: str | Path,
    dataset_name: str = "freshstack/queries-oct-2024",
) -> dict:
    rows = load_query_rows(dataset_name)
    query_ids = [str(row["query_id"]) for row in rows]
    splits = split_query_ids(query_ids, seed=SEED)
    validate_splits(splits, query_ids)

    manifest = {
        "seed": SEED,
        "dataset": dataset_name,
        "config": "langchain",
        "split": "test",
        "ratios": SPLIT_RATIOS,
        "counts": {
            name: len(query_ids)
            for name, query_ids in splits.items()
        },
        "splits": splits,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a deterministic FreshStack evaluation split."
    )
    parser.add_argument(
        "--output",
        default="evaluation/splits.json",
        help="Output manifest path.",
    )
    parser.add_argument(
        "--dataset",
        default="freshstack/queries-oct-2024",
        help="Hugging Face dataset name.",
    )
    args = parser.parse_args()

    manifest = create_split_manifest(args.output, args.dataset)
    print(json.dumps(manifest["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
