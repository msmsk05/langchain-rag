import pickle
import numpy as np
from pathlib import Path

from app.dataset_loader import CorpusLoader
from app.embeddings import EmbeddingService


BATCH_SIZE = 50

loader = CorpusLoader()
embedder = EmbeddingService()

records = loader.load()

batches_dir = Path("data/index/batches")
batches_dir.mkdir(parents=True, exist_ok=True)


for batch_number, start in enumerate(
    range(0, len(records), BATCH_SIZE),
    start=1
):

    embeddings_file = (
        batches_dir /
        f"batch_{batch_number:05d}.npy"
    )

    metadata_file = (
        batches_dir /
        f"batch_{batch_number:05d}.pkl"
    )

    if embeddings_file.exists():
        print(
            f"Skipping batch {batch_number}"
        )
        continue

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

    batch_embeddings = np.array(
        embeddings,
        dtype=np.float32
    )

    batch_metadata = [
        {
            "id": r["id"],
            "text": r["text"],
            "url": r["url"],
        }
        for r in batch
    ]

    np.save(
        embeddings_file,
        batch_embeddings
    )

    with open(
        metadata_file,
        "wb"
    ) as f:
        pickle.dump(
            batch_metadata,
            f
        )

    print(
        f"Saved batch {batch_number} "
        f"({end}/{len(records)})"
    )

print("Finished")