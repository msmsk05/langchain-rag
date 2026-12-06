from app.dataset_loader import CorpusLoader

loader = CorpusLoader()

records = loader.load()

sample = records[:1000]

chars = sum(len(r["text"]) for r in sample)

avg_chars = chars / len(sample)

estimated_tokens = avg_chars / 4

print("Average chars:", avg_chars)
print("Estimated avg tokens:", int(estimated_tokens))

total_tokens = estimated_tokens * len(records)

print("Estimated corpus tokens:", int(total_tokens))