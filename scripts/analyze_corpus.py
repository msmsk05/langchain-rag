from app.dataset_loader import CorpusLoader

loader = CorpusLoader()

records = loader.load()

lengths = [len(r["text"]) for r in records]

print("Records:", len(records))
print("Average length:", sum(lengths) / len(lengths))
print("Max length:", max(lengths))
print("Min length:", min(lengths))