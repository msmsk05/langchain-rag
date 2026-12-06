from app.retriever import Retriever
from app.generator import Generator


class RAGAssistant:
    def __init__(self):
        self.retriever = Retriever()
        self.generator = Generator()

    def ask(
        self,
        question: str,
        k: int = 10
    ):
        chunks = self.retriever.retrieve(
            question,
            k=k
        )

        answer = self.generator.generate(
            question,
            chunks
        )

        return {
            "answer": answer,
            "sources": [
                chunk["id"]
                for chunk in chunks
            ]
        }