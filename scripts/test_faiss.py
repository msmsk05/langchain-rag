import faiss
import numpy as np

from app.dataset_loader import CorpusLoader
from app.embeddings import EmbeddingService

loader = CorpusLoader()
embedder = EmbeddingService()

records = loader.load()[:10]

texts = [r["text"] for r in records]

embeddings = embedder.embed_batch(texts)

vectors = np.array(embeddings, dtype=np.float32)

print("Shape:", vectors.shape)

index = faiss.IndexFlatL2(vectors.shape[1])

index.add(vectors)

print("Total vectors:", index.ntotal)