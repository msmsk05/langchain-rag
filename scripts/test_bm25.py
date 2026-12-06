from app.bm25_retriever import BM25Retriever

retriever = BM25Retriever()

results = retriever.retrieve(
    "What is AgentExecutor?",
    k=10
)

for i, result in enumerate(
    results,
    start=1
):
    print("\n" + "=" * 80)
    print(f"RESULT {i}")
    print("=" * 80)

    print(result["id"])
    print()
    print(result["text"][:500])