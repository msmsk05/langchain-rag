# scripts/analyze_queries.py

from datasets import load_dataset

dataset = load_dataset(
    "freshstack/queries-oct-2024",
    "langchain",
    split="test"
)

print("Queries:", len(dataset))

sample = dataset[0]

print("\nQuery ID:")
print(sample["query_id"])

print("\nTitle:")
print(sample["query_title"])

print("\nNuggets:")
print(len(sample["nuggets"]))

gold_ids = set()

for nugget in sample["nuggets"]:
    gold_ids.update(
        nugget["relevant_corpus_ids"]
    )

print("\nUnique Relevant Documents:")
print(len(gold_ids))
