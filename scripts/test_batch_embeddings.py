from app.dataset_loader import CorpusLoader
from app.embeddings import EmbeddingService

loader = CorpusLoader()
embedder = EmbeddingService()

records = loader.load()

texts = [r["text"] for r in records]

embeddings = embedder.embed_batch(texts)

print("records:", len(records))
print("embeddings:", len(embeddings))
print("dimension:", len(embeddings[0]))