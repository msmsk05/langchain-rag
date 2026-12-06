from app.retriever import Retriever
from app.generator import Generator

question = "What is RunnableLambda in LangChain?"

retriever = Retriever()
generator = Generator()

chunks = retriever.retrieve(
    question,
    k=5
)

answer = generator.generate(
    question,
    chunks
)

print(answer)