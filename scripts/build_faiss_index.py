import faiss
import numpy as np

embeddings = np.load(
    "data/index/embeddings.npy"
)

print("Shape:", embeddings.shape)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(
    dimension
)

index.add(embeddings)

print(
    "Vectors in index:",
    index.ntotal
)

faiss.write_index(
    index,
    "data/index/index.faiss"
)

print("Index saved")