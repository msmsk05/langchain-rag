# scripts/inspect_dataset.py

from datasets import load_dataset

dataset = load_dataset(
    "freshstack/corpus-oct-2024",
    "langchain",
    split="train"
)

print(dataset)
print("\nColumns:")
print(dataset.column_names)

print("\nFirst Record:")
print(dataset[0])