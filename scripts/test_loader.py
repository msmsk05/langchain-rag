from app.dataset_loader import CorpusLoader


loader = CorpusLoader()

records = loader.load()

print(f"Loaded records: {len(records)}")

print("\nFirst record:\n")
print(records[0])