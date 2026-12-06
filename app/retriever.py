import pickle
import numpy as np
import faiss

from app.embeddings import EmbeddingService


class Retriever:
    def __init__(
        self,
        index_path="data/index/index.faiss",
        metadata_path="data/index/metadata.pkl",
        allowed_repositories: set[str] | frozenset[str] | None = None,
        exclude_template_files: bool = True,
        candidate_pool: int = 100,
    ):
        self.embedder = EmbeddingService()
        self.allowed_repositories = allowed_repositories
        self.exclude_template_files = exclude_template_files
        self.candidate_pool = candidate_pool
        self._query_embedding_cache: dict[str, list[float]] = {}

        self.index = faiss.read_index(
            index_path
        )

        with open(
            metadata_path,
            "rb"
        ) as f:
            self.metadata = pickle.load(f)

    def retrieve(
        self,
        question: str,
        k: int = 10,
        allowed_repositories: set[str] | None = None,
        exclude_template_files: bool | None = None,
        candidate_pool: int | None = None,
    ):
        if question in self._query_embedding_cache:
            query_embedding = self._query_embedding_cache[question]
        else:
            query_embedding = self.embedder.embed_text(question)
            self._query_embedding_cache[question] = query_embedding

        query_vector = np.array(
            [query_embedding],
            dtype=np.float32
        )

        repositories = (
            allowed_repositories
            if allowed_repositories is not None
            else self.allowed_repositories
        )
        exclude_templates = (
            self.exclude_template_files
            if exclude_template_files is None
            else exclude_template_files
        )
        pool_size = candidate_pool or self.candidate_pool

        distances, indices = self.index.search(
            query_vector,
            pool_size
        )

        results = []

        for distance, idx in zip(
            distances[0],
            indices[0]
        ):

            doc = self.metadata[idx]

            repo = doc["id"].split("/")[0]

            if repositories is not None and repo not in repositories:
                continue

            doc_id = doc["id"].lower()

            if exclude_templates and "/templates/" in doc_id:
                continue

            results.append(
                {
                    "id": doc["id"],
                    "text": doc["text"],
                    "url": doc["url"],
                    "score": float(distance),
                }
            )

            if len(results) >= k:
                break

        return results