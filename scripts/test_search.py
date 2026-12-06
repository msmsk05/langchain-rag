from app.embeddings import EmbeddingService
from app.vector_store import VectorStore

embedder = EmbeddingService()

store = VectorStore()
store.load()

query = "What license is used in this repository?"

query_embedding = embedder.embed_text(query)

results = store.search(
    query_embedding,
    k=3
)

for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print("Score:", result["score"])
    print("ID:", result["metadata"]["id"])
    print(result["metadata"]["text"][:300])
