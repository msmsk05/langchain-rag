import pickle
from pathlib import Path

import numpy as np


batches_dir = Path(
    "data/index/batches"
)

embedding_files = sorted(
    batches_dir.glob("*.npy")
)

all_embeddings = []
all_metadata = []


for embedding_file in embedding_files:

    metadata_file = embedding_file.with_suffix(
        ".pkl"
    )

    embeddings = np.load(
        embedding_file
    )

    with open(
        metadata_file,
        "rb"
    ) as f:
        metadata = pickle.load(f)

    all_embeddings.append(
        embeddings
    )

    all_metadata.extend(
        metadata
    )

    print(
        f"Merged {embedding_file.name}"
    )


final_embeddings = np.vstack(
    all_embeddings
)

np.save(
    "data/index/embeddings.npy",
    final_embeddings
)

with open(
    "data/index/metadata.pkl",
    "wb"
) as f:
    pickle.dump(
        all_metadata,
        f
    )

print(
    "Final shape:",
    final_embeddings.shape
)

print(
    "Metadata count:",
    len(all_metadata)
)