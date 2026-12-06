import faiss
import pickle
import numpy as np


class VectorStore:
    def __init__(
        self,
        index_path="data/index/index.faiss",
        metadata_path="data/index/metadata.pkl",
    ):
        self.index_path = index_path
        self.metadata_path = metadata_path

        self.index = None
        self.metadata = []

    def build(self, embeddings, metadata):
        vectors = np.array(embeddings, dtype=np.float32)

        dimension = vectors.shape[1]

        self.index = faiss.IndexFlatL2(dimension)

        self.index.add(vectors)

        self.metadata = metadata

    def save(self):
        faiss.write_index(
            self.index,
            self.index_path,
        )

        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def load(self):
        self.index = faiss.read_index(
            self.index_path
        )

        with open(self.metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

    def search(self, query_embedding, k=5):
        vector = np.array(
            [query_embedding],
            dtype=np.float32
        )

        distances, indices = self.index.search(
            vector,
            k
        )

        results = []

        for distance, idx in zip(
            distances[0],
            indices[0]
        ):
            results.append(
                {
                    "score": float(distance),
                    "metadata": self.metadata[idx]
                }
            )

        return results

    @property
    def size(self):
        if self.index is None:
            return 0

        return self.index.ntotal

