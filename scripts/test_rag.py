from app.rag import RAGAssistant

rag = RAGAssistant()

response = rag.ask(
    "What is RunnableLambda?"
)

print("\nANSWER\n")
print(response["answer"])

print("\nSOURCES\n")

for source in response["sources"]:
    print(source)