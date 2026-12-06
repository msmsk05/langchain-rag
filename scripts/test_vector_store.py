from app.dataset_loader import CorpusLoader
from app.embeddings import EmbeddingService
from app.vector_store import VectorStore

loader = CorpusLoader()
embedder = EmbeddingService()

records = loader.load()[:10]

texts = [r["text"] for r in records]

embeddings = embedder.embed_batch(texts)

metadata = [
    {
        "id": r["id"],
        "text": r["text"],
        "url": r["url"],
    }
    for r in records
]

store = VectorStore()

store.build(
    embeddings=embeddings,
    metadata=metadata,
)

print("Size before save:", store.size)

store.save()

store2 = VectorStore()

store2.load()

print("Size after load:", store2.size)

print(store2.metadata[0]["id"])
