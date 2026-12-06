# scripts/check_repos.py

import pickle

with open(
    "data/index/metadata.pkl",
    "rb"
) as f:
    metadata = pickle.load(f)

counts = {}

for item in metadata:

    repo = item["id"].split("/")[0]

    counts[repo] = counts.get(
        repo,
        0
    ) + 1

top = sorted(
    counts.items(),
    key=lambda x: x[1],
    reverse=True
)

for repo, count in top[:20]:
    print(repo, count)