import pickle
import numpy as np

from app.dataset_loader import CorpusLoader
from app.embeddings import EmbeddingService


BATCH_SIZE = 50



loader = CorpusLoader()
embedder = EmbeddingService()

records = loader.load()

all_embeddings = []
all_metadata = []


for start in range(
    0,
    len(records),
    BATCH_SIZE
):

    end = min(
        start + BATCH_SIZE,
        len(records)
    )

    batch = records[start:end]

    texts = [
        r["text"]
        for r in batch
    ]

    embeddings = embedder.embed_batch(texts)

    all_embeddings.extend(embeddings)

    all_metadata.extend(
        [
            {
                "id": r["id"],
                "text": r["text"],
                "url": r["url"],
            }
            for r in batch
        ]
    )

    

    print(
        f"Processed {end}/{len(records)}"
    )


embeddings_array = np.array(
    all_embeddings,
    dtype=np.float32
)

np.save(
    "data/index/embeddings.npy",
    embeddings_array
)

with open(
    "data/index/metadata.pkl",
    "wb"
) as f:
    pickle.dump(
        all_metadata,
        f
    )

print("Done")
print(
    "Embeddings shape:",
    embeddings_array.shape
)