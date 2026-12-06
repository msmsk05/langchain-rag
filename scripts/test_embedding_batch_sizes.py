from app.dataset_loader import CorpusLoader
from app.embeddings import EmbeddingService

loader = CorpusLoader()
embedder = EmbeddingService()

records = loader.load()

for batch_size in [25, 50, 75, 100]:

    try:
        texts = [
            r["text"]
            for r in records[:batch_size]
        ]

        embeddings = embedder.embed_batch(texts)

        print(
            f"SUCCESS batch_size={batch_size} "
            f"returned {len(embeddings)} embeddings"
        )

    except Exception as e:
        print(
            f"FAILED batch_size={batch_size}"
        )
        print(type(e).__name__)
        print(e)