# scripts/test_retriever.py

from app.retriever import Retriever

retriever = Retriever()

question = "What is AgentExecutor?"

results = retriever.retrieve(
    question,
    k=10
)

for i, result in enumerate(results, start=1):

    print("\n" + "=" * 80)
    print(f"RESULT {i}")
    print("=" * 80)

    print(result["id"])
    print()
    print(result["text"][:500])