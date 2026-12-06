# scripts/check_langchain_ratio.py

import pickle

with open(
    "data/index/metadata.pkl",
    "rb"
) as f:
    metadata = pickle.load(f)

langchain_count = 0

for item in metadata:
    if "langchain" in item["id"].lower():
        langchain_count += 1

print("Total:", len(metadata))
print("LangChain:", langchain_count)