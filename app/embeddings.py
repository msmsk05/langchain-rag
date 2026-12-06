import time

from openai import AzureOpenAI
from openai import RateLimitError

from app.config import get_settings


class EmbeddingService:
    def __init__(self):
        settings = get_settings()

        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

        self.model = settings.azure_openai_embedding_deployment

    def embed_text(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            model=self.model,
            input=text
        )

        return response.data[0].embedding

    def embed_batch(
        self,
        texts: list[str],
        max_retries: int = 5
    ) -> list[list[float]]:

        attempt = 0

        while attempt < max_retries:
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=texts
                )

                return [
                    item.embedding
                    for item in response.data
                ]

            except RateLimitError:

                attempt += 1

                wait_time = min(
                    60,
                    2 ** attempt
                )

                print(
                    f"Rate limited. "
                    f"Retrying in {wait_time}s "
                    f"(attempt {attempt}/{max_retries})"
                )

                time.sleep(wait_time)

        raise Exception(
            "Failed after maximum retries."
        )