import pickle

from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(
        self,
        metadata_path="data/index/metadata.pkl",
        allowed_repositories: set[str] | frozenset[str] | None = None,
    ):
        with open(
            metadata_path,
            "rb"
        ) as f:
            self.metadata = pickle.load(f)

        self.documents = []
        self.allowed_repositories = allowed_repositories

        for doc in self.metadata:

            repo = doc["id"].split("/")[0]

            if (
                self.allowed_repositories is not None
                and repo not in self.allowed_repositories
            ):
                continue

            if "/templates/" in doc["id"].lower():
                continue

            self.documents.append(doc)

        tokenized_corpus = [
            doc["text"].lower().split()
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(
            tokenized_corpus
        )

    def retrieve(
        self,
        query: str,
        k: int = 20
    ):
        tokens = query.lower().split()

        scores = self.bm25.get_scores(
            tokens
        )

        ranked = sorted(
            zip(scores, self.documents),
            reverse=True,
            key=lambda x: x[0]
        )

        results = []

        for score, doc in ranked[:k]:

            results.append(
                {
                    "id": doc["id"],
                    "text": doc["text"],
                    "url": doc["url"],
                    "score": float(score),
                }
            )

        return results
