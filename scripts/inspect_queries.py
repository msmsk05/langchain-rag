from datasets import load_dataset

dataset = load_dataset(
    "freshstack/queries-oct-2024",
    "langchain",
    split="test"
)

print(dataset)

print("\nColumns:")
print(dataset.column_names)

print("\nFirst record:")
print(dataset[0])