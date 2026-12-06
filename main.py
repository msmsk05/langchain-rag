from app.rag import RAGAssistant


def main():
    rag = RAGAssistant()

    print("=" * 60)
    print("LangChain Technical Assistant")
    print("Type 'exit' to quit")
    print("=" * 60)

    while True:

        question = input("\nQuestion: ").strip()

        if question.lower() in {
            "exit",
            "quit",
        }:
            break

        response = rag.ask(
            question
        )

        print("\nAnswer:\n")
        print(response["answer"])

        print("\nSources:\n")

        for source in response["sources"]:
            print("-", source)


if __name__ == "__main__":
    main()