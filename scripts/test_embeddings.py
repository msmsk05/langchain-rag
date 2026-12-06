from app.embeddings import EmbeddingService

service = EmbeddingService()

embedding = service.embed_text(
    "What is a LangChain retriever?"
)

print(type(embedding))
print(len(embedding))
print(embedding[:5])