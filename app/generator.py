from openai import AzureOpenAI

from app.config import get_settings


class Generator:
    def __init__(self):
        settings = get_settings()

        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

        self.model = settings.azure_openai_deployment

    def generate(
        self,
        question: str,
        retrieved_chunks: list[dict]
    ) -> str:

        context_parts = []

        for chunk in retrieved_chunks:
            context_parts.append(
                f"""
DOCUMENT ID: {chunk["id"]}

CONTENT:
{chunk["text"]}
"""
            )

        context = "\n\n".join(context_parts)

        system_prompt = """
You are a LangChain technical assistant.

Answer ONLY using the provided context.

Rules:
1. Do not use external knowledge.
2. If the context is insufficient, say so.
3. Be concise but complete.
4. Cite supporting document IDs at the end.
"""

        user_prompt = f"""
QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            
        )

        return response.choices[0].message.content